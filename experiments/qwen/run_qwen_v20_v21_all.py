"""Run V20 and V21 on idle, visible GPUs; train V21 once and reuse its checkpoint.

Run on the actual CUDA node. GPU indices supplied to --gpus are nvidia-smi
physical indices, filtered by an existing CUDA_VISIBLE_DEVICES allocation.
Each child is isolated by GPU UUID and uses cuda:0. No existing jobs are stopped.
"""
import argparse
import concurrent.futures as cf
import csv
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def smi(query,fields):
    r=subprocess.run(["nvidia-smi",f"--query-{query}={fields}","--format=csv,noheader,nounits"],
                     text=True,capture_output=True,check=True)
    return [[x.strip() for x in row] for row in csv.reader(r.stdout.splitlines()) if row]


def inventory():
    rows=smi("gpu","index,uuid,memory.used,utilization.gpu")
    active={row[0] for row in smi("compute-apps","gpu_uuid,pid") if len(row)>1}
    gpu=[]
    for idx,uuid,mem,util in rows:
        try:
            gpu.append(dict(index=int(idx),uuid=uuid,memory=int(mem),util=int(util),active=uuid in active))
        except ValueError:
            # Unknown utilization/memory should not be considered idle.
            continue
    return gpu


def visible(gpus,cvd):
    if cvd is None:
        return gpus
    if not cvd.strip() or cvd.strip()=="-1":
        return []
    chosen=[]
    for token in cvd.split(","):
        token=token.strip()
        matches=[g for g in gpus if str(g["index"])==token or g["uuid"].startswith(token)]
        if len(matches)!=1:
            raise ValueError(f"Cannot safely resolve CUDA_VISIBLE_DEVICES entry {token!r}; use an allocated node with full GPU UUIDs")
        if matches[0] not in chosen:
            chosen.append(matches[0])
    return chosen


def idle(gpu,max_memory=512):
    return not gpu["active"] and gpu["memory"]<=max_memory and gpu["util"]<=5


def make_tasks(a,folder):
    py=a.python
    checkpoint=folder/"v21-latent.pt"
    base=["--gpu","0","--dtype",a.dtype,"--train-tokens",str(a.train_tokens)]
    train=[py,"-u","run_qwen_v21.py","--gpu","0","--dtype",a.dtype,
           "--train-only","--train-deterministic","--denoise-steps",str(a.denoise_steps),
           "--teacher-tokens",str(a.teacher_tokens),
           "--train-steps",str(a.train_steps),"--calibration-steps",str(a.calibration_steps),
           "--checkpoint",str(checkpoint)]
    tasks=[("v21-train",train)]
    for version in (20,21):
        for suite,limit,tokens in (("fast",50,64),("generation",50,256),
                                   ("legacy",6,2048),("long",50,512)):
            if a.mode=="smoke":
                limit=min(limit,2)
                tokens=min(tokens,64)
            name=f"v{version}-{suite}"
            cmd=[py,"-u",f"run_qwen_v{version}.py"]+base+[
                 "--suite",suite,"--limit",str(limit),"--tokens",str(tokens),
                 "--output",str(folder/(name+".json"))]
            if version==21:
                cmd+=["--reuse-checkpoint","--checkpoint",str(checkpoint),
                       "--compare-deterministic","--denoise-steps",str(a.denoise_steps)]
            tasks.append((name,cmd))
    if a.latent_only:
        name="v21-latent-only-generation"
        tasks.append((name,[py,"-u","run_qwen_v21.py"]+base+["--suite","generation",
            "--limit","2" if a.mode=="smoke" else "50","--tokens","64" if a.mode=="smoke" else "256",
            "--source","latent","--reuse-checkpoint","--checkpoint",str(checkpoint),
            "--compare-deterministic","--denoise-steps",str(a.denoise_steps),
            "--output",str(folder/(name+".json"))]))
    return tasks


def wait_until_idle(gpu,max_memory,grace_seconds=30.,poll_seconds=2.):
    """Wait for driver cleanup or another process to release the GPU.

    Poll the UUID under the launcher's per-device lock. Never start a job
    while nvidia-smi reports another compute process, high utilization, or
    excess memory. A disappearing/unknown GPU is not safe to use.
    """
    deadline=time.monotonic()+grace_seconds
    announced=False
    while True:
        current=next((x for x in inventory() if x["uuid"]==gpu["uuid"]),None)
        if current is None:
            return False
        if idle(current,max_memory):
            if announced:
                print(f"GPU {gpu['index']} is idle again",flush=True)
            return True
        remaining=deadline-time.monotonic()
        if remaining<=0:
            return False
        if not announced:
            print(f"WAIT GPU {gpu['index']} cleanup/availability (up to {grace_seconds:g}s)",flush=True)
            announced=True
        time.sleep(min(poll_seconds,remaining))


def reuse_tasks(tasks,checkpoint,train_name):
    """Create a fresh evaluation plan from an existing trained checkpoint."""
    if not tasks or tasks[0][0]!=train_name:
        raise ValueError("First launcher task must be "+train_name)
    planned=[]
    for name,cmd in tasks[1:]:
        cmd=list(cmd)
        if "--checkpoint" in cmd:
            cmd[cmd.index("--checkpoint")+1]=str(checkpoint)
        planned.append((name,cmd))
    if not planned:
        raise ValueError("No evaluation tasks to run")
    return planned


def execute(task,gpu,folder,max_memory,grace_seconds=30.):
    name,cmd=task
    logfile=folder/(name+".log")
    lock_path=Path("/tmp")/f"dflash-{os.getuid()}-{gpu['uuid']}.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(name=name,gpu=gpu["index"],status="blocked",reason="GPU launcher lock busy")
        if not wait_until_idle(gpu,max_memory,grace_seconds):
            return dict(name=name,gpu=gpu["index"],status="blocked",reason="GPU remained busy or unavailable after grace period")
        env=os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"]=gpu["uuid"]
        started=time.monotonic()
        with logfile.open("w") as out:
            out.write(f"Physical GPU {gpu['index']} ({gpu['uuid']}); child cuda:0\n")
            out.write(f"Command: {cmd!r}\n")
            out.flush()
            completed=subprocess.run(cmd,env=env,stdout=out,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-started
        return dict(name=name,gpu=gpu["index"],status="passed" if completed.returncode==0 else "failed",
                    exit_code=completed.returncode,seconds=elapsed,log=str(logfile))


def main(task_factory=make_tasks, experiment="v21",description=__doc__,add_args=None):
    p=argparse.ArgumentParser(description=description)
    p.add_argument("--gpus",nargs="+",default=["auto"],help="auto or physical nvidia-smi indices, e.g. 6 7")
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--mode",choices=["smoke","full"],default="full")
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--teacher-tokens",type=int)
    p.add_argument("--train-steps",type=int)
    p.add_argument("--calibration-steps",type=int)
    p.add_argument("--train-tokens",type=int)
    p.add_argument("--denoise-steps",type=int,choices=[1,2],default=1)
    p.add_argument("--latent-only",action="store_true",help="Also run the retrieval-disabled GenerationEval ablation")
    p.add_argument("--max-idle-memory",type=int,default=512)
    p.add_argument("--gpu-idle-grace",type=float,default=30.,
                   help="Seconds to wait for GPU cleanup after a child exits; never interrupt another process")
    p.add_argument("--reuse-trained-checkpoint",
                   help="Skip training and evaluate an existing compatible checkpoint in a new run directory")
    p.add_argument("--output-dir")
    p.add_argument("--dry-run",action="store_true")
    if add_args is not None:
        add_args(p)
    a=p.parse_args()
    if not 0<=a.gpu_idle_grace<=3600 or a.max_idle_memory<0:
        p.error("GPU idle grace must be between 0 and 3600 seconds, and memory limit nonnegative")
    defaults=(2048,50,25,128) if a.mode=="smoke" else (16384,400,120,1024)
    for k,v in zip(("teacher_tokens","train_steps","calibration_steps","train_tokens"),defaults):
        if getattr(a,k) is None:
            setattr(a,k,v)
        if getattr(a,k)<1:
            p.error(f"{k} must be positive")
    prefix="v20-v21" if experiment=="v21" else experiment
    folder=Path(a.output_dir or ("logs/"+prefix+"-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))
    tasks=task_factory(a,folder)
    train_name=experiment+"-train"
    if not tasks or tasks[0][0]!=train_name:
        raise ValueError("First launcher task must be "+train_name)
    if a.reuse_trained_checkpoint:
        checkpoint=Path(a.reuse_trained_checkpoint).expanduser().resolve()
        if not a.dry_run and not checkpoint.is_file():
            p.error(f"Existing checkpoint not found: {checkpoint}")
        tasks=reuse_tasks(tasks,checkpoint,train_name)
    if a.dry_run:
        for name,cmd in tasks:
            print(name,cmd)
        return
    try:
        gpus=visible(inventory(),os.environ.get("CUDA_VISIBLE_DEVICES"))
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        p.error(f"Cannot inspect CUDA node: {exc}")
    if a.gpus!=["auto"]:
        try:
            requested=set(map(int,a.gpus))
        except ValueError:
            p.error("--gpus must be auto or integer physical indices")
        gpus=[g for g in gpus if g["index"] in requested]
        if {g["index"] for g in gpus}!=requested:
            p.error("Requested GPU is not visible in this allocation")
    free=[g for g in gpus if idle(g,a.max_idle_memory)]
    busy=[g["index"] for g in gpus if g not in free]
    print(f"Idle visible physical GPUs: {[g['index'] for g in free]}; skipped busy: {busy}",flush=True)
    if not free:
        p.error("No idle visible GPU; do not interrupt existing work")
    if folder.exists():
        p.error(f"Run directory already exists: {folder}")
    folder.mkdir(parents=True)
    status_path=folder/"status.json"
    # Train V21 immediately on one idle GPU. V20 tasks run in parallel;
    # V21 evaluations are released only after the checkpoint job succeeds.
    if a.reuse_trained_checkpoint:
        dependent=[]
        ready=list(tasks)
        print(f"Reusing trained checkpoint: {checkpoint}",flush=True)
    else:
        dependent=[t for t in tasks[1:] if t[0].startswith(experiment+"-")]
        ready=[tasks[0]]+[t for t in tasks[1:] if t not in dependent]
    pending={}
    available=list(free)
    results=[]

    def save():
        status=dict(mode=a.mode,folder=str(folder),reused_checkpoint=str(checkpoint) if a.reuse_trained_checkpoint else None,queued=[t[0] for t in ready+dependent],
                    running=[dict(name=t[0],gpu=g["index"]) for g,t in pending.values()],
                    results=results)
        tmp=status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status,indent=2))
        tmp.replace(status_path)

    with cf.ThreadPoolExecutor(max_workers=len(free)) as pool:
        while ready or pending:
            while ready and available:
                task=ready.pop(0)
                gpu=available.pop(0)
                print(f"START {task[0]} on physical GPU {gpu['index']}",flush=True)
                pending[pool.submit(execute,task,gpu,folder,a.max_idle_memory,a.gpu_idle_grace)]=(gpu,task)
            save()
            if not pending:
                break
            done,_=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
            for future in done:
                gpu,task=pending.pop(future)
                try:
                    r=future.result()
                except Exception as exc:
                    r=dict(name=task[0],gpu=gpu["index"],status="failed",reason=str(exc))
                if r["status"]=="blocked" and (available or pending):
                    # Another process acquired this GPU. Do not retry on
                    # that device; requeue once another worker is available.
                    ready.insert(0,task)
                    print(f"REQUEUE {r}",flush=True)
                    continue
                if r["status"]!="blocked":
                    available.append(gpu)
                results.append(r)
                print(f"END {r}",flush=True)
                if task[0]==train_name:
                    if r["status"]=="passed" and (folder/(experiment+"-latent.pt")).is_file():
                        ready.extend(dependent)
                    else:
                        results.extend(dict(name=t[0],status="skipped",reason=experiment.upper()+" training failed") for t in dependent)
                    dependent.clear()
        if ready or dependent:
            results.extend(dict(name=t[0],status="skipped",reason="No remaining idle GPU or training unavailable")
                           for t in ready+dependent)
            ready.clear()
            dependent.clear()
        save()
    print(f"Results: {folder}",flush=True)
    if any(x["status"]!="passed" for x in results) or len(results)!=len(tasks):
        raise SystemExit(2)


if __name__=="__main__":
    main()
