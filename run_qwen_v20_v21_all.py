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


def execute(task,gpu,folder,max_memory):
    name,cmd=task
    logfile=folder/(name+".log")
    lock_path=Path("/tmp")/f"dflash-{os.getuid()}-{gpu['uuid']}.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(name=name,gpu=gpu["index"],status="blocked",reason="GPU launcher lock busy")
        current=next((x for x in inventory() if x["uuid"]==gpu["uuid"]),None)
        if current is None or not idle(current,max_memory):
            return dict(name=name,gpu=gpu["index"],status="blocked",reason="GPU became busy")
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
    p.add_argument("--output-dir")
    p.add_argument("--dry-run",action="store_true")
    if add_args is not None:
        add_args(p)
    a=p.parse_args()
    defaults=(2048,50,25,128) if a.mode=="smoke" else (16384,400,120,1024)
    for k,v in zip(("teacher_tokens","train_steps","calibration_steps","train_tokens"),defaults):
        if getattr(a,k) is None:
            setattr(a,k,v)
        if getattr(a,k)<1:
            p.error(f"{k} must be positive")
    prefix="v20-v21" if experiment=="v21" else experiment
    folder=Path(a.output_dir or ("logs/"+prefix+"-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))
    tasks=task_factory(a,folder)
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
    train_name=experiment+"-train"
    if not tasks or tasks[0][0]!=train_name:
        raise ValueError("First launcher task must be "+train_name)
    dependent=[t for t in tasks[1:] if t[0].startswith(experiment+"-")]
    ready=[tasks[0]]+[t for t in tasks[1:] if t not in dependent]
    pending={}
    available=list(free)
    results=[]

    def save():
        status=dict(mode=a.mode,folder=str(folder),queued=[t[0] for t in ready+dependent],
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
                pending[pool.submit(execute,task,gpu,folder,a.max_idle_memory)]=(gpu,task)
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
