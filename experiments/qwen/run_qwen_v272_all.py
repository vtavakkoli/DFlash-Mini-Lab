"""Schedule model-specific V27.1 predictor training and independent validation
on idle allocated GPUs, with resumable checkpoint reuse and explicit stages.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.run_qwen_v20_v21_all import inventory,visible,idle,execute
from experiments.qwen.run_qwen_v26_scale_all import quota_headroom,MODELS


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","pilot","full","existing","oracle"],default="full")
    p.add_argument("--models",nargs="+",choices=list(MODELS),default=["0.8b","2b","4b"])
    p.add_argument("--seeds",nargs="+",type=int,default=[2701]);p.add_argument("--gpus",nargs="+",default=["auto"])
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--revision",action="append",default=[],metavar="MODEL=SHA")
    p.add_argument("--reference-checkpoint",help="Existing 2B V27 predictor for paired ablation or --stage existing")
    p.add_argument("--allow-reference-dtype-transfer",action="store_true")
    p.add_argument("--reuse",action="append",default=[],metavar="MODEL:SEED=PATH")
    p.add_argument("--natural-jsonl");p.add_argument("--teacher-tokens",type=int)
    p.add_argument("--train-steps",type=int);p.add_argument("--finetune-steps",type=int);p.add_argument("--calibration-steps",type=int)
    p.add_argument("--validation-windows",type=int);p.add_argument("--min-validation-examples",type=int)
    p.add_argument("--shortlist",type=int,default=32768);p.add_argument("--dim",type=int,default=384)
    p.add_argument("--batch-size",type=int,default=16);p.add_argument("--horizon",type=int,choices=[16,32],default=32)
    p.add_argument("--checkpoint-max-width",type=int,default=32);p.add_argument("--checkpoint-budget-mb",type=int,default=1024)
    p.add_argument("--profile-widths",nargs="+",type=int,default=[2,3,4,5,6,7,8,9,12,16,24,32,64,128])
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512,2048]);p.add_argument("--profile-repeats",type=int,default=2)
    p.add_argument("--calibration-prompts",type=int,default=3);p.add_argument("--retrieval-tokens",type=int,default=512)
    p.add_argument("--confirmation-tokens",type=int,default=512);p.add_argument("--confirmation-repeats",type=int,default=2)
    p.add_argument("--longform-tokens",type=int,default=1024);p.add_argument("--longform-repeats",type=int,default=1)
    p.add_argument("--baseline-widths",nargs="+",type=int,default=[8,32]);p.add_argument("--native-hf",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--assistant",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--neural-query-interval",type=int,default=1);p.add_argument("--neural-warmup",type=int,default=0)
    p.add_argument("--max-idle-memory",type=int,default=512);p.add_argument("--gpu-idle-grace",type=float,default=60)
    p.add_argument("--min-headroom-gib",type=float,default=3);p.add_argument("--python",default=sys.executable)
    p.add_argument("--output-dir",type=Path);p.add_argument("--dry-run",action="store_true")
    return p


def check_args(p,a):
    a.revisions={};a.reused={}
    for entry in a.revision:
        key,sep,sha=entry.partition("=")
        if not sep or key not in MODELS or key in a.revisions or not re.fullmatch(r"[a-fA-F0-9]{40}",sha):p.error("--revision expects unique MODEL=40-digit SHA")
        a.revisions[key]=sha
    for entry in a.reuse:
        key,sep,path=entry.partition("=");label,sc,seed=key.partition(":")
        if not sep or not sc or label not in a.models or not seed.isdigit() or int(seed) not in a.seeds or key in a.reused:
            p.error("--reuse expects MODEL:SEED=PATH for a requested model/seed")
        if not a.dry_run and not Path(path).is_file():p.error(f"reuse checkpoint missing: {path}")
        a.reused[key]=str(Path(path).resolve())
    if a.stage=="existing" and (a.models!=["2b"] or len(a.seeds)!=1 or not a.reference_checkpoint):p.error("--stage existing requires --models 2b, one seed and --reference-checkpoint")
    if len(set(a.models))!=len(a.models) or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not 2<=a.checkpoint_max_width<=32:
        p.error("invalid model, seed or checkpoint width")
    if (min(a.profile_widths)<2 or max(a.profile_widths)>128 or min(a.profile_contexts)<4
        or min(a.checkpoint_budget_mb,a.profile_repeats,a.retrieval_tokens,a.confirmation_tokens,a.confirmation_repeats,
               a.longform_tokens,a.longform_repeats,a.baseline_widths[0],a.batch_size,a.shortlist,a.dim,a.neural_query_interval)<1
        or not 2<=min(a.baseline_widths)<=max(a.baseline_widths)<=128 or not 1<=a.calibration_prompts<=4
        or not all(math.isfinite(x) and x>=0 for x in (a.min_headroom_gib,a.gpu_idle_grace))
        or a.max_idle_memory<0 or a.neural_warmup<0):p.error("invalid budgets or profile geometry")
    if a.stage in ("full","existing") and (a.confirmation_repeats<2 or a.confirmation_tokens<128):
        p.error("full confirmation requires >=2 repeats and >=128 tokens")
    for path in (a.reference_checkpoint,a.natural_jsonl):
        if path and not a.dry_run and not Path(path).is_file():p.error(f"missing input: {path}")
    if a.stage=="smoke":defaults=(4096,30,20,20,128,1)
    elif a.stage=="pilot":defaults=(65536,1500,500,250,1000,500)
    else:defaults=(262144,3000,1500,500,3000,1500)
    for k,v in zip(("teacher_tokens","train_steps","finetune_steps","calibration_steps","validation_windows","min_validation_examples"),defaults):
        if getattr(a,k) is None:setattr(a,k,v)
        if getattr(a,k)<1:p.error(f"{k} must be positive")
    if a.min_validation_examples>a.validation_windows:p.error("validation sample budget too small")
    if a.stage in ("full","existing","pilot") and not set([16,32])<=set(a.profile_widths) and a.checkpoint_max_width==32:
        p.error("widths 16 and 32 are required for the requested wider-checkpoint study")


def tasks(a,folder):
    result=[]
    def add(name,cmd,artifact,deps=()):
        result.append(dict(name=name,cmd=cmd,artifact=str(artifact),deps=list(deps)))
    for label in a.models:
        for seed in (a.seeds[:1] if a.stage=="oracle" else a.seeds):
            stem=f"{label}-seed{seed}"
            common=[a.python,"-u","run_qwen_v272.py","--gpu","0","--model",MODELS[label],"--dtype",a.dtype,
                "--seed",str(seed),"--horizon",str(a.horizon),"--output-dir",str(folder/(stem+"-eval")),
                "--profile-widths",*map(str,a.profile_widths),"--profile-contexts",*map(str,a.profile_contexts),
                "--baseline-widths",*map(str,a.baseline_widths)]
            revision=a.revisions.get(label)
            if revision:common+=["--model-revision",revision]
            for key in ("checkpoint_max_width","checkpoint_budget_mb","profile_repeats","calibration_prompts",
                        "retrieval_tokens","confirmation_tokens","confirmation_repeats","longform_tokens","longform_repeats",
                        "neural_query_interval","neural_warmup"):
                common+=["--"+key.replace("_","-"),str(getattr(a,key))]
            common+=["--native-hf" if a.native_hf else "--no-native-hf"]
            if a.stage=="oracle":
                add(stem+"-eval",common+["--stage","diagnostic"],folder/(stem+"-eval")/"finished.json");continue
            if a.assistant and label!="0.8b":
                common+=["--assistant-model",MODELS["0.8b"]]
                if a.revisions.get("0.8b"):common+=["--assistant-revision",a.revisions["0.8b"]]
            ref=a.reference_checkpoint if label=="2b" else None
            if a.stage=="existing":
                ck=str(Path(ref).resolve());deps=[]
                if a.allow_reference_dtype_transfer:common+=["--allow-dtype-transfer"]
            elif f"{label}:{seed}" in a.reused:
                ck=a.reused[f"{label}:{seed}"];deps=[]
            else:
                ck=str(folder/(stem+"-predictor.pt"));deps=[stem+"-train"]
                cmd=[a.python,"-u","qwen_v272_train.py","--gpu","0","--model",MODELS[label],"--dtype",a.dtype,
                     "--seed",str(seed),"--horizon",str(a.horizon),"--checkpoint",ck]
                if revision:cmd+=["--model-revision",revision]
                for key in ("teacher_tokens","train_steps","finetune_steps","calibration_steps","validation_windows",
                            "min_validation_examples","shortlist","dim","batch_size"):
                    # 4B collection still fits an A30; free the target before
                    # training. Use half batch for the largest teacher.
                    value=min(a.batch_size,8) if key=="batch_size" and label=="4b" else getattr(a,key)
                    cmd+=["--"+key.replace("_","-"),str(value)]
                if a.natural_jsonl:cmd+=["--natural-jsonl",str(Path(a.natural_jsonl).resolve())]
                if ref:
                    cmd+=["--reference-checkpoint",str(Path(ref).resolve())]
                    if a.allow_reference_dtype_transfer:cmd+=["--allow-reference-dtype-transfer"]
                add(deps[0],cmd,ck)
            if ref and a.stage!="existing":
                common+=["--reference-checkpoint",str(Path(ref).resolve())]
                if a.allow_reference_dtype_transfer:common+=["--allow-reference-dtype-transfer"]
            stage={"smoke":"smoke","pilot":"screen","full":"confirm","existing":"confirm"}[a.stage]
            add(stem+"-eval",common+["--stage",stage,"--checkpoint",ck],folder/(stem+"-eval")/"finished.json",deps)
    return result


def main():
    p=parser();a=p.parse_args();check_args(p,a)
    folder=a.output_dir or Path("logs/v272-"+a.stage+"-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    work=tasks(a,folder)
    if a.dry_run:print(json.dumps(work,indent=2));return
    if folder.exists():p.error("output directory already exists")
    fs=shutil.disk_usage(folder.parent if folder.parent.exists() else Path.cwd()).free/1024**3;quota=quota_headroom()
    print(f"Filesystem free={fs:.2f} GiB quota={quota}",flush=True)
    if a.min_headroom_gib and (fs<a.min_headroom_gib or quota and quota["headroom_gib"]<a.min_headroom_gib):p.error("storage quota preflight failed")
    if quota is None:print("WARNING: user quota unknown",flush=True)
    gpus=visible(inventory(),os.environ.get("CUDA_VISIBLE_DEVICES"))
    if a.gpus!=["auto"]:
        requested=set(map(int,a.gpus));gpus=[g for g in gpus if g["index"] in requested]
        if {g["index"] for g in gpus}!=requested:p.error("requested GPU not visible")
    free=[g for g in gpus if idle(g,a.max_idle_memory)]
    print("Idle visible physical GPUs:",[g["index"] for g in free],flush=True)
    if not free:p.error("no idle allocated GPUs")
    folder.mkdir(parents=True)
    atomic_json(folder/"manifest.json",dict(stage=a.stage,models=a.models,seeds=a.seeds,dtype=a.dtype,tasks=work,quota=quota,revisions=a.revisions))
    queued=list(work);running={};results={};available=list(free)
    def save():
        atomic_json(folder/"status.json",dict(stage=a.stage,queued=[t["name"] for t in queued],
            running=[dict(name=t["name"],gpu=g["index"]) for g,t in running.values()],results=list(results.values())))
    with cf.ThreadPoolExecutor(max_workers=len(free)) as pool:
        while queued or running:
            doomed=[t for t in queued if any(d in results and results[d]["status"]!="passed" for d in t["deps"])]
            for t in doomed:
                queued.remove(t);results[t["name"]]=dict(name=t["name"],status="skipped",reason="dependency failed")
            ready=[t for t in queued if all(d in results and results[d]["status"]=="passed" for d in t["deps"])]
            while ready and available:
                t=ready.pop(0);queued.remove(t);g=available.pop(0)
                print(f"START {t['name']} on GPU {g['index']}",flush=True)
                running[pool.submit(execute,(t["name"],t["cmd"]),g,folder,a.max_idle_memory,a.gpu_idle_grace)]=(g,t)
            save()
            if not running:
                for t in queued:results[t["name"]]=dict(name=t["name"],status="blocked",reason="no idle GPU or dependency")
                queued.clear();break
            done,_=cf.wait(running,return_when=cf.FIRST_COMPLETED)
            for future in done:
                g,t=running.pop(future)
                try:r=future.result()
                except Exception as exc:r=dict(name=t["name"],gpu=g["index"],status="failed",reason=str(exc))
                if r["status"]=="blocked" and (available or running):
                    queued.insert(0,t);print("REQUEUE",r,flush=True);continue
                if r["status"]!="blocked":available.append(g)
                if r["status"]=="passed" and not Path(t["artifact"]).is_file():r.update(status="failed",reason="expected artifact missing")
                results[t["name"]]=r;print("END",r,flush=True)
            save()
    save();print("Results:",folder,flush=True)
    if len(results)!=len(work) or any(r["status"]!="passed" for r in results.values()):raise SystemExit(2)

if __name__=="__main__":main()
