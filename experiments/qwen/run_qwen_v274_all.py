"""One-command staged V27.4 evidence campaign, with a fixed progress heartbeat.

Uses only allocated, idle GPUs; attaches to a pre-existing V27.3 confirmation
rather than restarting it. Independent work overlaps while dependencies wait.
No package installation, cache download, or termination of outside jobs.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass,field
from experiments.qwen.run_qwen_v20_v21_all import inventory,visible,idle
from experiments.qwen.run_qwen_v26_scale_all import quota_headroom,MODELS
from experiments.qwen.qwen_v24_train import atomic_json

SEEDS=(27301,27302,27303)
COUNTS={"fast":100,"confirmation":100,"longform":40}
# Prespecified planning priors in seconds per request (12 arms, A30).
# Replaced by observed suite ETA once the child reports progress.
PRIORS={"fast":20.,"confirmation":125.,"longform":240.}
CORE=["baseline","hf_greedy"]+[f"{m}_w{w}" for w in (8,32)
     for m in ("full","checkpoint","record_replay","chunk4","chunk8")]
PILOT=["baseline","hf_greedy","checkpoint_w32","chunk4_w32","chunk8_w32","adaptive_w32"]
ADAPT=["baseline","hf_greedy","checkpoint_w32","record_replay_w32","chunk4_w32","chunk8_w32","adaptive_w32"]

@dataclass
class Job:
    name:str
    kind:str
    out:Path
    cmd:list=field(default_factory=list)
    deps:list=field(default_factory=list)
    suites:dict=field(default_factory=dict)
    rate:float=1.
    estimate:float=600.
    external_seed:int=0
    status:str="queued"
    reason:str=""
    gpu:int|None=None
    started:float|None=None
    ended:float|None=None
    reference:Path|None=None
    model:str=""
    mode:str=""

def read_json(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return None

def pinned(s):return bool(isinstance(s,str) and re.fullmatch(r"[a-fA-F0-9]{40}",s))

def cached_revision(name):
    try:
        # Run in the selected existing HF environment; local-only.
        x=subprocess.run([sys.executable,"-c",
              "from pathlib import Path;from transformers.utils.hub import cached_file;import sys;"
              "p=cached_file(sys.argv[1],'config.json',local_files_only=True);print(Path(p).parent.name)",name],
              capture_output=True,text=True,timeout=45)
        rev=x.stdout.strip().splitlines()[-1] if x.stdout.strip() else ""
        return rev if x.returncode==0 and pinned(rev) else None
    except (OSError,subprocess.TimeoutExpired):return None

def attach_path(source,seed):
    return source/f"2b-float32-seed{seed}"/"confirmation.json"

def full_reference(path,seed,revision):
    d=read_json(path)
    if not d:return False
    env=d.get("environment",{});rows=d.get("rows",[])
    return (env.get("model")==MODELS["2b"] and env.get("dtype")=="float32"
            and env.get("seed")==seed and env.get("stage")=="confirm"
            and env.get("revision")==revision and env.get("repeats")==2
            and d.get("suite")=="confirmation" and d.get("expected")==100 and len(rows)==100
            and len({(r.get("prompt_id"),r.get("repeat")) for r in rows})==100
            and len({r.get("prompt_id") for r in rows})==50
            and all(r.get("max_tokens")==512 and bool(r.get("reference_ids"))
                    and set(CORE)<=r.get("methods",{}).keys() for r in rows))

def old_live(source):
    try:
        r=subprocess.run(["ps","-u",str(os.getuid()),"-o","args="],capture_output=True,text=True,timeout=10)
        return any(source.name in l and ("run_qwen_v273_all.py" in l or "experiments.qwen.run_qwen_v273 " in l)
                   and "run_qwen_v274_all" not in l and not l.startswith("grep ") for l in r.stdout.splitlines())
    except (OSError,subprocess.TimeoutExpired):return False

def split_cpus(cpus,slots,budget):
    """Use at most allocation and budget; disjoint slots when CPUs>=GPUs."""
    ids=sorted(set(cpus))[:budget]
    if slots<1 or len(ids)<slots:raise ValueError("need at least one allocated CPU per GPU")
    q,r=divmod(len(ids),slots);out=[];pos=0
    for i in range(slots):
        n=q+(i<r);out.append(ids[pos:pos+n]);pos+=n
    return out

def bench_cmd(out,label,rev,seed,suites,methods=None,stage="confirm",dtype="float32",limit=None,repeats=None,profile=False):
    cmd=[sys.executable,"-u","-m","experiments.qwen.run_qwen_v274_bench","--stage",stage,
         "--model",MODELS[label],"--model-revision",rev or "UNAVAILABLE","--dtype",dtype,
         "--gpu","0","--seed",str(seed),"--suites",*suites,"--output-dir",str(out)]
    if methods:cmd+=["--methods",*methods]
    if limit is not None:cmd+=["--limit",str(limit)]
    if repeats is not None:cmd+=["--repeats",str(repeats)]
    if profile:cmd+=["--profile-only"]
    return cmd

def make_jobs(root,source,revisions):
    jobs=[];main=revisions.get("2b");small=revisions.get("0.8b")
    def add_bench(name,label,seed,suites,methods=None,deps=(),dtype="float32",stage="confirm",limit=None,repeats=None):
        out=root/name;rev=revisions.get(label)
        sizes={s: (2 if stage=="smoke" else min(COUNTS[s]//2,limit)* (repeats or 2) if limit else COUNTS[s]) for s in suites}
        rate=(len(methods)/12 if methods else 14/12)*(.65 if label=="0.8b" else 1.)
        estimate=(180 if stage=="smoke" else 900)+sum(sizes[s]*PRIORS[s]*rate for s in sizes)
        j=Job(name,"bench",out,bench_cmd(out,label,rev,seed,suites,methods,stage,dtype,limit,repeats),
              list(deps),sizes,rate,estimate,model=label)
        if not rev:j.status="blocked";j.reason="pinned locally cached model revision unavailable"
        jobs.append(j);return j
    for label in ("2b","0.8b"):
        add_bench(f"{label}-smoke",label,SEEDS[0],["fast","confirmation"],PILOT,stage="smoke")
    # Old campaign stays live. Reuse complete request matrices by identity.
    for seed in SEEDS:
        j=add_bench(f"2b-original-confirm-seed{seed}","2b",seed,["confirmation"],CORE)
        if main:j.kind="reuse";j.status="attaching";j.reference=attach_path(source,seed);j.external_seed=seed
    # Longest independent work can execute on spare GPUs first.
    for seed in SEEDS:
        for suite in ("longform","fast"):
            add_bench(f"2b-{suite}-seed{seed}","2b",seed,[suite],deps=["2b-smoke"])
        add_bench(f"2b-adaptive-confirm-seed{seed}","2b",seed,["confirmation"],ADAPT,deps=["2b-smoke"])
        add_bench(f"0.8b-transfer-seed{seed}","0.8b",seed,["confirmation","longform","fast"],deps=["0.8b-smoke"])
    add_bench("2b-bf16-diagnostics","2b",SEEDS[0],["fast"],dtype="bfloat16",limit=8,repeats=1)
    j=add_bench("2b-bf16-confirm","2b",SEEDS[0],["confirmation"],deps=["2b-bf16-diagnostics"],dtype="bfloat16")
    j.kind="bf16"
    for mode in ("greedy","ngram","mtp"):
        jobs.append(Job(f"vllm-{mode}","external",root/f"vllm-{mode}.json",
                        deps=["2b-original-confirm-seed27301"],suites={"external":100},estimate=3600,mode=mode))
    for mode in ("dense","chunk4","chunk8"):
        jobs.append(Job(f"dram-{mode}","ncu",root/f"dram-{mode}.json",deps=["2b-smoke"],
                        estimate=900,model="2b",mode=mode))
    return jobs

TERMINAL={"passed","reused","failed","blocked","unsupported"}
OK={"passed","reused"}

def tail_text(path,n=65536):
    try:
        with Path(path).open("rb") as f:
            f.seek(0,2);f.seek(max(0,f.tell()-n));return f.read().decode(errors="replace")
    except OSError:return ""

def progress(job,root,source):
    """Read atomic output/progress; never interpret incomplete exactness as failed."""
    if job.status=="reused":return 100,100,0
    if job.status=="attaching":
        d=read_json(job.reference) or {};n=len(d.get("rows",[]))
        log=source/f"2b-float32-seed{job.external_seed}.log"
        matches=re.findall(r"confirmation (\d+)/100 ETA=(\d+)s",tail_text(log))
        eta=int(matches[-1][1]) if matches and int(matches[-1][0])==n else max(0,(100-n)*PRIORS["confirmation"])
        return n,100,eta
    if job.kind=="external":
        d=read_json(job.out) or {};n=len(d.get("rows",[]));total=d.get("summary",{}).get("expected",100)
        t=(time.monotonic()-job.started) if job.started else 0
        eta=t*(total-n)/n if n else job.estimate
        return n,total,max(0,eta)
    total=sum(job.suites.values())
    if not total:return (int(job.status in TERMINAL),1,0 if job.status in TERMINAL else job.estimate)
    done=0;remain=0;seen=False
    log=tail_text(root/(job.name+".log"))
    matches={s:(int(k),int(e),int(t)) for s,k,e,t in re.findall(r"(fast|confirmation|longform) (\d+)/(\d+) ETA=(\d+)s",log)}
    for suite,expected in job.suites.items():
        d=read_json(job.out/(suite+".json")) or {}
        n=len(d.get("rows",[]));done+=n;seen=seen or bool(d)
        if n>=expected:continue
        if suite in matches and matches[suite][0]==n:remain+=matches[suite][2]
        else:remain+=(expected-n)*PRIORS[suite]*job.rate
    if not seen and job.status not in TERMINAL:
        remain+=max(0,(180 if job.name.endswith("-smoke") else 900)-(time.monotonic()-job.started if job.started else 0))
    return done,total,0 if job.status in TERMINAL else max(0,remain)

def duration(seconds):
    if seconds is None or not math.isfinite(seconds):return "unknown"
    n=max(0,int(seconds));return f"{n//3600:02d}:{n%3600//60:02d}:{n%60:02d}"

def campaign_eta(jobs,remaining,slots):
    """DAG-aware approximate list schedule, including attached external jobs."""
    if slots<1:return None
    machine=[0.]*slots;finish={}
    # Running and attached work has priority. Attached workers consume slots too.
    active=[j for j in jobs if j.status in ("running","attaching")]
    for j in active:
        i=min(range(slots),key=lambda k:machine[k])
        machine[i]+=remaining.get(j.name,j.estimate);finish[j.name]=machine[i]
    for j in jobs:
        if j.status in TERMINAL:finish[j.name]=0.
    pending=[j for j in jobs if j.status=="queued"]
    while pending:
        ready=[j for j in pending if all(d in finish for d in j.deps)]
        if not ready:return None
        j=max(ready,key=lambda x:remaining.get(x.name,x.estimate));pending.remove(j)
        dependency=max((finish[d] for d in j.deps),default=0.)
        i=min(range(slots),key=lambda k:max(machine[k],dependency))
        machine[i]=max(machine[i],dependency)+remaining.get(j.name,j.estimate);finish[j.name]=machine[i]
    return max(machine,default=0.)

def external_python(requested):
    candidates=[requested] if requested else [str(Path(".venv-vllm/bin/python")),sys.executable]
    for p in candidates:
        if not p:continue
        try:
            r=subprocess.run([p,"-c","import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('vllm') else 1)"],
                            capture_output=True,timeout=20)
            if r.returncode==0:return p
        except (OSError,subprocess.TimeoutExpired):pass
    return None

def smoke_ok(j):
    """Require observed exact baseline/HF. Report unsupported routes explicitly."""
    for suite,expected in j.suites.items():
        d=read_json(j.out/(suite+".json")) or {};rows=d.get("rows",[])
        if len(rows)!=expected:return False
        for r in rows:
            if not all(r.get("methods",{}).get(m,{}).get("exact") for m in ("baseline","hf_greedy")):return False
            for m,result in r.get("methods",{}).items():
                if not result.get("exact") and m not in d.get("environment",{}).get("skipped",{}):return False
    return True

def execute(job,gpu,cpus,root,max_memory):
    lock_path=Path("/tmp")/f"dflash-{os.getuid()}-{gpu['uuid']}.lock"
    with lock_path.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return "busy","GPU locked by another launcher"
        current=next((x for x in inventory() if x["uuid"]==gpu["uuid"]),None)
        if not current or not idle(current,max_memory):return "busy","GPU no longer idle"
        env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]=gpu["uuid"];env["HF_HUB_OFFLINE"]="1"
        for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):env[k]=str(len(cpus))
        env["TOKENIZERS_PARALLELISM"]="false"
        cmd=list(job.cmd)
        if shutil.which("taskset"):cmd=["taskset","-c",",".join(map(str,cpus)),*cmd]
        with (root/(job.name+".log")).open("a") as f:
            print("physical GPU",gpu["index"],gpu["uuid"],"CPU allocation",cpus,"command",cmd,file=f,flush=True)
            result=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:return "failed",f"child exit {result.returncode}; inspect log"
        if job.name.endswith("-smoke") and not smoke_ok(job):return "failed","smoke token or runtime check failed"
        if job.kind=="ncu":
            counterfile=root/(job.name+".csv")
            contents=tail_text(counterfile,1024*1024)
            if not ("dram__bytes_read.sum" in contents and "dram__bytes_write.sum" in contents and read_json(job.out)):
                return "unsupported","no hardware-counter data returned"
        return "passed",""

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reuse-confirm",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,default=Path("logs/v274-final"))
    p.add_argument("--main-revision");p.add_argument("--secondary-revision")
    p.add_argument("--external-python",help="separate compatible vLLM interpreter")
    p.add_argument("--gpus",nargs="+",default=["auto"]);p.add_argument("--cpus",type=int,default=320)
    p.add_argument("--poll",type=int,default=30);p.add_argument("--max-idle-memory",type=int,default=512)
    p.add_argument("--idle-timeout-min",type=int,default=180);p.add_argument("--min-headroom-gib",type=float,default=2)
    p.add_argument("--no-ncu",action="store_true");p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    if a.cpus<1 or a.poll<2 or a.max_idle_memory<0 or a.idle_timeout_min<1 or a.min_headroom_gib<0:p.error("invalid resource limits")
    if a.main_revision and not pinned(a.main_revision) or a.secondary_revision and not pinned(a.secondary_revision):p.error("revision must be pinned 40-hex")
    root=a.output_dir;source=a.reuse_confirm
    old_envs=[read_json(source/f"2b-float32-seed{s}"/"environment.json") or {} for s in SEEDS]
    old_revs={d.get("revision") for d in old_envs if pinned(d.get("revision"))}
    if len(old_revs)>1:p.error("existing confirmation revisions disagree")
    old_rev=next(iter(old_revs),None)
    if a.main_revision and old_rev and a.main_revision!=old_rev:p.error("requested revision differs from existing run")
    main_rev=a.main_revision or old_rev or (None if a.dry_run else cached_revision(MODELS["2b"]))
    second=a.secondary_revision or (None if a.dry_run else cached_revision(MODELS["0.8b"]))
    revisions={"2b":main_rev,"0.8b":second}
    if a.dry_run:
        placeholder="0"*40
        jobs=make_jobs(root,source,{k:v or placeholder for k,v in revisions.items()})
        print(json.dumps([dict(name=j.name,kind=j.kind,dependencies=j.deps,suites=j.suites,cmd=j.cmd) for j in jobs],indent=2));return
    if not main_rev:p.error("main model revision unavailable; cache 2B locally or supply --main-revision")
    root.parent.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(root.parent).free/1024**3;quota=quota_headroom()
    if free<a.min_headroom_gib or quota and quota["headroom_gib"]<a.min_headroom_gib:p.error("storage preflight failed")
    gpu_set=visible(inventory(),os.environ.get("CUDA_VISIBLE_DEVICES"))
    if a.gpus!=["auto"]:
        try:requested=set(map(int,a.gpus))
        except ValueError:p.error("GPU identifiers must be integers or auto")
        gpu_set=[g for g in gpu_set if g["index"] in requested]
        if {g["index"] for g in gpu_set}!=requested:p.error("requested GPU not allocated/visible")
    if not gpu_set:p.error("no visible allocated GPUs")
    gpu_set=sorted(gpu_set,key=lambda g:g["index"])
    available=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else list(range(os.cpu_count() or 1))
    cpus=split_cpus(available,len(gpu_set),a.cpus)
    cpu_map={g["index"]:c for g,c in zip(gpu_set,cpus)}
    root.mkdir(exist_ok=False)
    jobs=make_jobs(root,source,revisions);byname={j.name:j for j in jobs};vpy=external_python(a.external_python)
    ncu=shutil.which("ncu") if not a.no_ncu else None
    for j in jobs:
        if j.kind=="external" and not vpy:j.status="unsupported";j.reason="vLLM not found in configured interpreter; no auto-install"
        if j.kind=="ncu" and not ncu:j.status="unsupported";j.reason="Nsight Compute CLI unavailable or disabled"
    atomic_json(root/"plan.json",dict(revisions=revisions,reused_source=str(source),gpus=gpu_set,
        cpu_map=cpu_map,external_python=vpy,ncu=ncu,jobs=[dict(name=j.name,kind=j.kind,dependencies=j.deps,
        suites=j.suites,cmd=j.cmd) for j in jobs],note="Independent stages overlap; estimated wall time is provisional."))
    print("V27.4 campaign",root,"visible GPUs",[g["index"] for g in gpu_set],"CPU budget",sum(map(len,cpus)),
          "assigned threads per GPU",[len(c) for c in cpus],"external",vpy,"ncu",ncu,flush=True)
    start=time.monotonic();running={};last_launch=start
    def mark(j,status,reason=""):
        j.status=status;j.reason=reason
        if status in TERMINAL:j.ended=time.monotonic()
        print(f"{status.upper()} {j.name}: {reason}",flush=True)
    def save():
        prog={j.name:progress(j,root,source) for j in jobs}
        rem={k:v[2] for k,v in prog.items()}
        # Do not assume unrelated occupied GPUs will become available.
        devices={x["uuid"]:x for x in inventory()}
        idle_count=sum(g["uuid"] in devices and idle(devices[g["uuid"]],a.max_idle_memory) for g in gpu_set)
        active_count=sum(j.status in ("running","attaching") for j in jobs)
        slots=min(len(gpu_set),idle_count+active_count)
        eta=0 if all(j.status in TERMINAL for j in jobs) else campaign_eta(jobs,rem,slots)
        elapsed=time.monotonic()-start
        counts={s:sum(j.status==s for j in jobs) for s in sorted({j.status for j in jobs})}
        total=sum(v[1] for v in prog.values());done=sum(v[0] for v in prog.values())
        finish=(dt.datetime.now().astimezone()+dt.timedelta(seconds=eta)).isoformat(timespec="seconds") if eta is not None else None
        state=dict(elapsed_seconds=elapsed,eta_seconds=eta,estimated_finish=finish,completed_units=done,planned_units=total,estimated_available_slots=slots,
                   jobs=[dict(name=j.name,kind=j.kind,status=j.status,reason=j.reason,gpu=j.gpu,output=str(j.out),
                    reference=str(j.reference) if j.reference else None,completed=prog[j.name][0],expected=prog[j.name][1],
                    eta_seconds=prog[j.name][2]) for j in jobs],counts=counts)
        atomic_json(root/"status.json",state)
        print(f"PROGRESS elapsed={duration(elapsed)} | overall ETA~{duration(eta)} | finish~{finish or 'unknown'} | {counts} | observed units {done}/{total}",flush=True)
        for j in jobs:
            if j.status in ("running","attaching"):
                d,e,t=prog[j.name];print(f"  {j.name} GPU={j.gpu if j.gpu is not None else 'external'} {d}/{e} ETA~{duration(t)}",flush=True)
    try:
        with cf.ThreadPoolExecutor(max_workers=len(gpu_set)) as executor:
            while True:
                live=old_live(source)
                for j in jobs:
                    if j.status=="attaching":
                        if full_reference(j.reference,j.external_seed,main_rev):
                            j.out=j.reference.parent;mark(j,"reused","complete pinned original confirmation")
                        elif not live:
                            # Never overwrite the original incomplete evidence.
                            j.reference=None;j.kind="bench";j.status="queued"
                            print("Original run not live; queue missing confirmation in new directory",j.name,flush=True)
                for f,(j,g) in list(running.items()):
                    if not f.done():continue
                    running.pop(f)
                    try:status,reason=f.result()
                    except Exception as exc:status,reason="failed",f"{type(exc).__name__}: {exc}"
                    if status=="busy":j.status="queued";j.started=None;j.gpu=None
                    else:mark(j,status,reason)
                # Resolve prerequisite results before claiming a device.
                for j in jobs:
                    if j.status!="queued":continue
                    parents=[byname[n] for n in j.deps]
                    if any(x.status in TERMINAL and x.status not in OK for x in parents):
                        mark(j,"blocked","prerequisite failed/unsupported");continue
                    if not all(x.status in OK for x in parents):continue
                    if j.kind=="external":
                        parent=parents[0];ref=parent.out/"confirmation.json"
                        if not full_reference(ref,SEEDS[0],main_rev):
                            mark(j,"blocked","reference not complete and pinned");continue
                        j.reference=ref;j.cmd=[vpy,"-u","-m","experiments.qwen.run_qwen_v273_external",
                            "--reference",str(ref),"--mode",j.mode,"--speculative-tokens","7","--output",str(j.out)]
                    elif j.kind=="ncu":
                        j.cmd=[ncu,"--target-processes","all","--nvtx","--nvtx-include","v274-memory/",
                            "--kernel-name","regex:checkpoint_kernel","--metrics","dram__bytes_read.sum,dram__bytes_write.sum",
                            "--csv","--units","base","--log-file",str(root/(j.name+".csv")),sys.executable,"-u",
                            "-m","experiments.qwen.run_qwen_v274_memory","--model",MODELS["2b"],"--revision",main_rev,
                            "--mode",j.mode,"--output",str(j.out)]
                    elif j.kind=="bf16":
                        d=read_json(parents[0].out/"environment.json") or {}
                        caps=sorted({8,32}&set(d.get("checkpoint_widths",[])))
                        if not caps:mark(j,"unsupported","BF16 checkpoint cap not admitted; see precision diagnostics");continue
                        if "--widths" not in j.cmd:j.cmd+=["--widths",*map(str,caps)]
                if all(j.status in TERMINAL for j in jobs):save();break
                active_gpu={g["uuid"] for _,g in running.values()}
                current={g["uuid"]:g for g in inventory()}
                free=[g for g in gpu_set if g["uuid"] not in active_gpu and g["uuid"] in current and idle(current[g["uuid"]],a.max_idle_memory)]
                ready=[j for j in jobs if j.status=="queued" and j.cmd and all(byname[n].status in OK for n in j.deps)]
                # Smoke before full; then longest jobs first to reduce idle tail.
                ready.sort(key=lambda j:(not j.name.endswith("-smoke"),-j.estimate,j.name))
                for j,g in zip(ready,free):
                    j.status="running";j.gpu=g["index"];j.started=time.monotonic();last_launch=j.started
                    f=executor.submit(execute,j,g,cpu_map[g["index"]],root,a.max_idle_memory);running[f]=(j,g)
                    print("START",j.name,"GPU",j.gpu,flush=True)
                if running or any(j.status=="attaching" for j in jobs):last_launch=time.monotonic()
                elif ready and time.monotonic()-last_launch>a.idle_timeout_min*60:
                    for j in ready:mark(j,"blocked","idle GPU wait deadline exceeded")
                save();time.sleep(a.poll)
    finally:
        # No external process is signaled.  All child logs and partial files preserved.
        save()
    from experiments.qwen.qwen_v274_report import write_report
    result=write_report(root)
    print("FINISHED",root,"report",root/"paper-evidence.json","ready screens",result.get("screens"),flush=True)
    return 0 if all(j.status in OK for j in jobs) else 2

if __name__=="__main__":raise SystemExit(main())
