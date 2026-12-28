"""Launch matched BF16/FP32 V27.1 workers on idle allocated CUDA GPUs."""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import shutil
import sys
from pathlib import Path
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.run_qwen_v20_v21_all import inventory,visible,idle,execute
from experiments.qwen.run_qwen_v26_scale_all import quota_headroom


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","diagnostic","screen","confirm"],default="screen")
    p.add_argument("--model",default="Qwen/Qwen3.5-2B");p.add_argument("--model-revision")
    p.add_argument("--gpus",nargs="+",default=["auto"]);p.add_argument("--dtypes",nargs="+",choices=["bfloat16","float32"],default=["bfloat16","float32"])
    p.add_argument("--checkpoint");p.add_argument("--fp32-checkpoint");p.add_argument("--allow-dtype-transfer",action="store_true")
    p.add_argument("--seed",type=int,default=2701);p.add_argument("--horizon",type=int,choices=[16,32],default=32)
    p.add_argument("--retrieval-width",type=int,default=128)
    p.add_argument("--profile-widths",nargs="+",type=int,default=[2,3,4,5,6,7,8,9,12,16,17,18,20,24,32,64,128])
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512,2048])
    p.add_argument("--profile-repeats",type=int,default=2);p.add_argument("--calibration-prompts",type=int,default=3)
    p.add_argument("--verify-backend",choices=["auto","original"],default="auto")
    p.add_argument("--checkpoint-mode",choices=["auto","off"],default="auto")
    p.add_argument("--legacy-tokens",type=int,default=512);p.add_argument("--oracle-tokens",type=int,default=128)
    p.add_argument("--retrieval-prompts",type=int,default=6);p.add_argument("--retrieval-tokens",type=int,default=512)
    p.add_argument("--confirmation-tokens",type=int,default=256);p.add_argument("--confirmation-repeats",type=int,default=2)
    p.add_argument("--max-idle-memory",type=int,default=512);p.add_argument("--gpu-idle-grace",type=float,default=60)
    p.add_argument("--min-headroom-gib",type=float,default=2);p.add_argument("--python",default=sys.executable)
    p.add_argument("--output-dir",type=Path);p.add_argument("--dry-run",action="store_true")
    return p


def tasks(a,folder):
    result=[]
    for dtype in dict.fromkeys(a.dtypes):
        ck=a.checkpoint if dtype=="bfloat16" else (a.fp32_checkpoint or (a.checkpoint if a.allow_dtype_transfer else None))
        cmd=[a.python,"-u","run_qwen_v271.py","--stage",a.stage,"--model",a.model,"--gpu","0","--dtype",dtype,
             "--seed",str(a.seed),"--horizon",str(a.horizon),"--output-dir",str(folder/dtype),
             "--profile-widths",*map(str,[w for w in a.profile_widths if w<=max(a.horizon+1,a.retrieval_width)]),
             "--profile-contexts",*map(str,a.profile_contexts)]
        for key in ("retrieval_width","profile_repeats","calibration_prompts","verify_backend","checkpoint_mode","legacy_tokens",
                    "oracle_tokens","retrieval_prompts","retrieval_tokens","confirmation_tokens","confirmation_repeats"):
            cmd+=["--"+key.replace("_","-"),str(getattr(a,key))]
        if a.model_revision:cmd+=["--model-revision",a.model_revision]
        if ck and a.stage!="diagnostic":
            cmd+=["--checkpoint",str(Path(ck).resolve())]
            if dtype=="float32" and not a.fp32_checkpoint and a.allow_dtype_transfer:cmd+=["--allow-dtype-transfer"]
        result.append((dtype,cmd))
    return result


def main():
    p=parser();a=p.parse_args()
    folder=a.output_dir or Path("logs/v271-"+a.stage+"-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    if a.min_headroom_gib<0 or a.gpu_idle_grace<0 or a.max_idle_memory<0:p.error("invalid resource limits")
    work=tasks(a,folder)
    if a.stage=="confirm" and any("--checkpoint" not in c for _,c in work):
        p.error("confirmation needs a predictor checkpoint for each dtype; explicit --allow-dtype-transfer permits the same BF16-trained predictor on FP32")
    for path in (a.checkpoint,a.fp32_checkpoint):
        if path and not a.dry_run and not Path(path).is_file():p.error(f"checkpoint missing: {path}")
    if a.dry_run:
        print(json.dumps(work,indent=2));return
    if folder.exists():p.error("output directory already exists")
    fs=shutil.disk_usage(folder.parent if folder.parent.exists() else Path.cwd()).free/1024**3
    quota=quota_headroom()
    print(f"Filesystem free={fs:.2f} GiB; quota={quota}",flush=True)
    if a.min_headroom_gib and (fs<a.min_headroom_gib or quota and quota["headroom_gib"]<a.min_headroom_gib):
        p.error("storage preflight failed; free quota or use --min-headroom-gib after checking available storage")
    if quota is None:print("WARNING: user quota unknown",flush=True)
    gpus=visible(inventory(),os.environ.get("CUDA_VISIBLE_DEVICES"))
    if a.gpus!=["auto"]:
        requested=set(map(int,a.gpus));gpus=[g for g in gpus if g["index"] in requested]
        if {g["index"] for g in gpus}!=requested:p.error("requested GPU not visible")
    free=[g for g in gpus if idle(g,a.max_idle_memory)]
    print("Idle visible physical GPUs:",[g["index"] for g in free],flush=True)
    if not free:p.error("no idle allocated GPUs")
    folder.mkdir(parents=True)
    atomic_json(folder/"manifest.json",dict(stage=a.stage,model=a.model,dtypes=a.dtypes,tasks=work,quota=quota))
    queued=list(work);running={};results=[];available=list(free)
    def save():
        atomic_json(folder/"status.json",dict(stage=a.stage,queued=[n for n,_ in queued],
            running=[dict(name=t[0],gpu=g["index"]) for g,t in running.values()],results=results))
    with cf.ThreadPoolExecutor(max_workers=min(len(free),len(work))) as pool:
        while queued or running:
            while queued and available:
                t=queued.pop(0);g=available.pop(0)
                print(f"START {t[0]} on physical GPU {g['index']}",flush=True)
                running[pool.submit(execute,t,g,folder,a.max_idle_memory,a.gpu_idle_grace)]=(g,t)
                if len(running)>=len(work):break
            save()
            if not running:
                results.extend(dict(name=n,status="blocked",reason="no idle GPU") for n,_ in queued);queued.clear();break
            done,_=cf.wait(running,return_when=cf.FIRST_COMPLETED)
            for future in done:
                g,t=running.pop(future)
                try:r=future.result()
                except Exception as exc:r=dict(name=t[0],gpu=g["index"],status="failed",reason=str(exc))
                if r["status"]=="blocked" and (available or running):
                    queued.insert(0,t);print("REQUEUE",r,flush=True);continue
                if r["status"]!="blocked":available.append(g)
                if r["status"]=="passed" and not (folder/t[0]/"finished.json").is_file():r.update(status="failed",reason="missing finished artifact")
                results.append(r);print("END",r,flush=True)
            save()
    save();print("Results:",folder,flush=True)
    if len(results)!=len(work) or any(r["status"]!="passed" for r in results):raise SystemExit(2)

if __name__=="__main__":main()
