"""Schedule independent V27.3 precision/order repetitions on idle GPUs."""
import argparse
import concurrent.futures as cf
import os
from pathlib import Path
import shutil
import sys
import time
from experiments.qwen.run_qwen_v20_v21_all import inventory,visible,idle,execute
from experiments.qwen.run_qwen_v26_scale_all import quota_headroom,MODELS
from experiments.qwen.qwen_v24_train import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","confirm"],default="smoke")
    p.add_argument("--models",nargs="+",choices=MODELS,default=["2b"])
    p.add_argument("--dtypes",nargs="+",choices=["float32","bfloat16"],default=["float32","bfloat16"])
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--gpus",nargs="+",default=["auto"])
    p.add_argument("--suites",nargs="+",choices=["fast","confirmation","longform"],default=["fast","confirmation","longform"])
    p.add_argument("--repeats",type=int);p.add_argument("--limit",type=int)
    p.add_argument("--revision",action="append",default=[],help="model label=exact Hub revision; required for confirm")
    p.add_argument("--min-headroom-gib",type=float,default=2)
    p.add_argument("--max-idle-memory",type=int,default=512);p.add_argument("--gpu-idle-grace",type=float,default=60)
    p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    try:rev=dict(x.split("=",1) for x in a.revision)
    except ValueError:p.error("revision must be label=revision")
    import re
    if a.stage=="confirm" and any(not re.fullmatch(r"[a-fA-F0-9]{40}",rev.get(m,"")) for m in a.models):
        p.error("confirmation requires a pinned 40-hex revision for every model")
    seeds=a.seeds or ([27301] if a.stage=="smoke" else [27301,27302,27303])
    if a.min_headroom_gib<0 or a.max_idle_memory<0 or not 0<=a.gpu_idle_grace<=3600:p.error("invalid resource limits")
    tasks=[]
    for label in dict.fromkeys(a.models):
        for dtype in dict.fromkeys(a.dtypes):
            for seed in dict.fromkeys(seeds):
                name=f"{label}-{dtype}-seed{seed}"
                cmd=[sys.executable,"-u","-m","experiments.qwen.run_qwen_v273","--stage",a.stage,
                     "--model",MODELS[label],"--dtype",dtype,"--gpu","0","--seed",str(seed),
                     "--suites",*a.suites,"--output-dir",str(a.output_dir/name)]
                if label in rev:cmd+=["--model-revision",rev[label]]
                if a.repeats is not None:cmd+=["--repeats",str(a.repeats)]
                if a.limit is not None:cmd+=["--limit",str(a.limit)]
                tasks.append((name,cmd))
    if a.dry_run:
        for name,cmd in tasks:print(name,cmd)
        return
    parent=a.output_dir.parent;parent.mkdir(parents=True,exist_ok=True)
    quota=quota_headroom();free=shutil.disk_usage(parent).free/1024**3
    print(f"Filesystem free={free:.2f} GiB; quota={quota}",flush=True)
    if free<a.min_headroom_gib or quota and quota["headroom_gib"]<a.min_headroom_gib:p.error("storage preflight failed")
    gpus=visible(inventory(),os.environ.get("CUDA_VISIBLE_DEVICES"))
    if a.gpus!=["auto"]:
        try:requested=set(map(int,a.gpus))
        except ValueError:p.error("gpus must be auto or integer physical indices")
        gpus=[g for g in gpus if g["index"] in requested]
        if {g["index"] for g in gpus}!=requested:p.error("requested GPU not visible")
    free=[g for g in gpus if idle(g,a.max_idle_memory)]
    print("Idle visible physical GPUs:",[g["index"] for g in free],flush=True)
    if not free:p.error("no idle visible GPU")
    a.output_dir.mkdir(exist_ok=False)
    queue=list(tasks);running={};results=[]
    def save():
        atomic_json(a.output_dir/"status.json",dict(queued=[n for n,_ in queue],
            running=[dict(name=t[0],gpu=g["index"]) for t,g in running.values()],results=results))
    with cf.ThreadPoolExecutor(max_workers=len(free)) as pool:
        while queue or running:
            while queue and free:
                task=queue.pop(0);gpu=free.pop(0)
                print("START",task[0],"on physical GPU",gpu["index"],flush=True)
                fut=pool.submit(execute,task,gpu,a.output_dir,a.max_idle_memory,a.gpu_idle_grace)
                running[fut]=(task,gpu)
            save()
            if not running:break
            done,_=cf.wait(running,return_when=cf.FIRST_COMPLETED)
            for fut in done:
                task,gpu=running.pop(fut)
                try:r=fut.result()
                except Exception as exc:r=dict(name=task[0],gpu=gpu["index"],status="failed",reason=str(exc))
                results.append(r);print("END",r,flush=True)
                if r.get("status")!="blocked":free.append(gpu)
            save()
    # Do not silently drop tasks on GPUs claimed by other users.
    for name,_ in queue:results.append(dict(name=name,status="blocked",reason="no remaining idle GPU"))
    queue.clear();save();print("Results:",a.output_dir,flush=True)
    raise SystemExit(0 if all(r["status"]=="passed" for r in results) else 2)

if __name__=="__main__":main()
