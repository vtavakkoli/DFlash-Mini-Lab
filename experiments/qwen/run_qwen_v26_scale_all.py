"""Allocation-aware V26 scaling scheduler: ceiling first, then independent training/evaluation."""
import argparse
import concurrent.futures as cf
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from experiments.qwen.qwen_v26_scale_corpus import write_corpus
from experiments.qwen.qwen_v26_scale_oracle import audited_oracle,execution_policy
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.run_qwen_v20_v21_all import inventory,visible,idle,execute

MODELS={"0.8b":"Qwen/Qwen3.5-0.8B","2b":"Qwen/Qwen3.5-2B","4b":"Qwen/Qwen3.5-4B"}


def oracle_admission(data,model,dtype,threshold,revision=None,policy=None):
    if policy is not None and execution_policy(data.get("config",{}))!=policy:return None
    if (data.get("environment",{}).get("target")!=model
        or data.get("environment",{}).get("dtype")!=dtype
        or data.get("environment",{}).get("requested_revision")!=revision
        or data.get("config",{}).get("experiment")!="oracle" or data.get("config",{}).get("suite")!="ceiling"
        or data.get("config",{}).get("repeats",0)<2 or data.get("config",{}).get("limit",0)<3
        or data.get("config",{}).get("tokens",0)<64):return None
    for control in ("baseline","optimized_greedy"):
        m=data.get("summary",{}).get(control,{})
        if not m.get("all_exact") or m.get("completed")!=m.get("expected") or not m.get("completed"):return None
    good=[(m["speedup_vs_optimized_greedy"],name) for name,m in data.get("summary",{}).items()
        if name.startswith("oracle_") and m.get("all_exact") and m.get("completed")==m.get("expected")
        and audited_oracle(data,name)
        and m.get("controlled_fraction")==1. and m.get("physical_delay_ms")==0.
        and m.get("accepted",0)>0 and m.get("acceptance")==1.
        and m.get("speedup_vs_optimized_greedy",0)>=threshold]
    return max(good,default=None)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","retest","oracle","confirm"],default="oracle")
    p.add_argument("--models",nargs="+",choices=list(MODELS),default=list(MODELS))
    p.add_argument("--gpus",nargs="+",default=["auto"])
    p.add_argument("--revision",action="append",default=[],metavar="LABEL=SHA",help="Optional pinned target revision, repeat for each size")
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="bfloat16")
    p.add_argument("--native-greedy",action=argparse.BooleanOptionalAction,default=False)
    p.add_argument("--last-logits",action=argparse.BooleanOptionalAction,default=False)
    p.add_argument("--verify-backend",choices=["auto","original","triton","native"],default="auto")
    p.add_argument("--checkpoint-mode",choices=["auto","off"],default="auto")
    p.add_argument("--seeds",nargs="+",type=int,default=[2601,2602,2603])
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--teacher-tokens",type=int,default=262144)
    p.add_argument("--train-steps",type=int,default=3000);p.add_argument("--finetune-steps",type=int,default=1500)
    p.add_argument("--calibration-steps",type=int,default=500)
    p.add_argument("--min-validation-examples",type=int,default=2000)
    p.add_argument("--teacher-max-new",type=int,default=256);p.add_argument("--block",type=int,default=8)
    p.add_argument("--dim",type=int,default=192);p.add_argument("--shortlist",type=int,default=8192);p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--reuse-checkpoint",type=Path,help="Existing checkpoint for stage retest (one model/seed, no retraining)")
    p.add_argument("--natural-jsonl",help="Optional authorized external documents, JSONL")
    p.add_argument("--oracle-run",type=Path,help="Previous completed oracle directory")
    p.add_argument("--min-oracle-speedup",type=float,default=2.)
    p.add_argument("--override-oracle-gate",action="store_true",help="Explicitly run confirmation even if the ceiling did not pass")
    p.add_argument("--oracle-limit",type=int,default=5);p.add_argument("--oracle-tokens",type=int,default=128)
    p.add_argument("--oracle-repeats",type=int,default=2)
    p.add_argument("--confirmation-repeats",type=int,default=2)
    p.add_argument("--confirmation-tokens",type=int,default=256)
    p.add_argument("--checkpoint-budget-mb",type=int,default=256)
    p.add_argument("--profile-widths",nargs="+",type=int,default=[2,3,4,5,8,9,16,32])
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512,2048])
    p.add_argument("--profile-repeats",type=int,default=1)
    p.add_argument("--physical-delay-ms",type=float,default=1.)
    p.add_argument("--max-idle-memory",type=int,default=512)
    p.add_argument("--gpu-idle-grace",type=float,default=60.)
    p.add_argument("--min-headroom-gib",type=float,default=12.,help="Minimum available filesystem/user quota GiB (0 disables threshold)")
    p.add_argument("--hf-baselines",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--output-dir",type=Path);p.add_argument("--dry-run",action="store_true")
    return p


def check_args(p,a):
    a.revisions={}
    for entry in a.revision:
        label,sep,sha=entry.partition("=")
        if not sep or label not in MODELS or not re.fullmatch(r"[a-fA-F0-9]{40}",sha) or label in a.revisions:
            p.error("--revision must be one immutable 40-digit commit SHA per model label")
        a.revisions[label]=sha
    if (len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or min(a.profile_widths)<2
        or not {2,4,8,16,32}<=set(a.profile_widths) or max(a.profile_widths)>128
        or min(a.profile_contexts)<4 or min(a.teacher_tokens,a.train_steps,a.finetune_steps,
            a.calibration_steps,a.min_validation_examples,a.block,a.dim,a.shortlist,a.batch_size,
            a.oracle_limit,a.oracle_tokens,a.oracle_repeats,a.confirmation_repeats,a.confirmation_tokens,
            a.checkpoint_budget_mb,a.profile_repeats)<1
        or a.teacher_max_new<=a.block or min(a.teacher_tokens,a.shortlist)<2
        or not all(math.isfinite(x) and x>=0 for x in (a.min_headroom_gib,a.gpu_idle_grace,a.physical_delay_ms))
        or a.max_idle_memory<0 or not math.isfinite(a.min_oracle_speedup) or a.min_oracle_speedup<1):
        p.error("invalid scaling parameters")
    if a.stage=="confirm" and (len(a.seeds)<3 or a.confirmation_repeats<2):
        p.error("independent confirmation requires >=3 distinct training seeds and >=2 repeats")
    if a.stage=="confirm" and not a.oracle_run and not a.override_oracle_gate:
        p.error("confirmation requires --oracle-run (or an explicit --override-oracle-gate)")
    if a.natural_jsonl and not Path(a.natural_jsonl).is_file():p.error("natural JSONL not found")
    if a.stage=="retest":
        if len(a.models)!=1 or len(a.seeds)!=1 or not a.reuse_checkpoint or not a.reuse_checkpoint.is_file():
            p.error("retest requires one --models label, one --seeds value and an existing --reuse-checkpoint")
        if a.natural_jsonl:p.error("retest does not train a corpus")
    elif a.reuse_checkpoint:p.error("--reuse-checkpoint requires --stage retest")


def make_tasks(a,folder,labels):
    tasks=[];smoke=a.stage in ("smoke","retest");retest=a.stage=="retest"
    def add(name,cmd,deps=(),artifact=None):
        tasks.append(dict(name=name,cmd=cmd,deps=list(deps),artifact=str(artifact) if artifact else None))
    for label in labels:
        target=MODELS[label]
        common=[a.python,"-u","run_qwen_v26_scale.py","--gpu","0","--model",target,"--dtype",a.dtype,
                "--profile-widths",*map(str,a.profile_widths),"--profile-contexts",*map(str,[64] if smoke else a.profile_contexts),
                "--profile-repeats",str(a.profile_repeats),"--checkpoint-budget-mb",str(a.checkpoint_budget_mb)]
        common+=["--native-greedy" if a.native_greedy else "--no-native-greedy",
                 "--last-logits" if a.last_logits else "--no-last-logits",
                 "--verify-backend",a.verify_backend,"--checkpoint-mode",a.checkpoint_mode]
        revision=getattr(a,"revisions",{}).get(label)
        if revision:common+=["--model-revision",revision]
        if a.stage in ("oracle","smoke","retest"):
            name=f"{label}-oracle";output=folder/(name+".json")
            add(name,common+["--experiment","oracle","--suite","ceiling","--limit",str(1 if smoke else a.oracle_limit),
                "--tokens",str(32 if smoke else a.oracle_tokens),"--repeats",str(1 if smoke else a.oracle_repeats),
                "--oracle-widths",*map(str,[2,4,8] if smoke else [2,4,8,16,32]),
                "--fractions",*map(str,[0.,.5,1.] if smoke else [0.,.25,.5,.75,1.]),
                "--physical-delay-ms",str(0. if smoke else a.physical_delay_ms),"--output",str(output)],artifact=output)
        if a.stage not in ("confirm","smoke","retest"):continue
        for seed in a.seeds[:1] if smoke else a.seeds:
            stem=f"{label}-seed{seed}";checkpoint=a.reuse_checkpoint.resolve() if retest else folder/(stem+"-latent.pt")
            train=stem+"-train"
            cmd=[a.python,"-u","run_qwen_v26.py","--gpu","0","--model",target,"--dtype",a.dtype,"--train-only",
                "--checkpoint",str(checkpoint),"--seed",str(seed),"--teacher-tokens",str(2048 if smoke else a.teacher_tokens),
                "--train-steps",str(50 if smoke else a.train_steps),"--finetune-steps",str(50 if smoke else a.finetune_steps),
                "--calibration-steps",str(25 if smoke else a.calibration_steps),
                "--min-validation-examples",str(1 if smoke else a.min_validation_examples),
                "--teacher-max-new",str(a.teacher_max_new),"--block",str(a.block),"--dim",str(a.dim),
                "--shortlist",str(a.shortlist),"--batch-size",str(a.batch_size),
                "--corpus-file",str(folder/"scale-corpus.jsonl")]
            if revision:cmd+=["--model-revision",revision]
            if not retest:add(train,cmd,artifact=checkpoint)
            for exp,suite,limit,tokens,repeats in [
                ("accuracy","fast",2 if smoke else 50,32 if smoke else 64,1),
                ("compare","confirmation",2 if smoke else 50,32 if smoke else a.confirmation_tokens,1 if smoke else a.confirmation_repeats)]:
                name=stem+"-"+exp;output=folder/(name+".json")
                cmd=common+["--experiment",exp,"--suite",suite,"--limit",str(limit),"--tokens",str(tokens),
                    "--repeats",str(repeats),"--seed",str(seed),"--source","latent","--checkpoint",str(checkpoint),
                    "--output",str(output),"--hf-baselines" if a.hf_baselines else "--no-hf-baselines"]
                if label!="0.8b" and exp=="compare" and a.hf_baselines:cmd+=["--assistant-model",MODELS["0.8b"]]
                add(name,cmd,() if retest else (train,),output)
    return tasks


def quota_headroom():
    """Interpret common GNU quota -s output, including LRZ NFS rows. Unknown
    quota formats are not conflated with available filesystem space."""
    try:r=subprocess.run(["quota","-s"],capture_output=True,text=True,timeout=8)
    except (OSError,subprocess.TimeoutExpired):return None
    def gib(token):
        m=re.fullmatch(r"([0-9.]+)([KMGTPE]?)(?:i?B)?\*?",token,re.I)
        if not m:return None
        return float(m[1])*1024**("KMGTPE".find(m[2].upper())-2) if m[2] else float(m[1])/1024**2
    candidates=[]
    for line in r.stdout.splitlines():
        # LRZ prints mount/name on one line and usage/soft/hard on next.
        parts=line.split()
        if parts and gib(parts[0]) is None:parts=parts[1:]
        if len(parts)<3:continue
        used,soft,hard=map(gib,parts[:3])
        if used is not None and soft is not None and hard is not None and soft>0 and hard>=soft:
            candidates.append(dict(used_gib=used,soft_gib=soft,hard_gib=hard,headroom_gib=soft-used,raw=line.strip()))
    return min(candidates,key=lambda x:x["headroom_gib"],default=None)


def main():
    p=parser();a=p.parse_args();check_args(p,a)
    labels=list(dict.fromkeys(a.models));admission={}
    if a.stage=="confirm" and a.oracle_run:
        admitted=[]
        for label in labels:
            path=a.oracle_run/(label+"-oracle.json")
            result=oracle_admission(json.loads(path.read_text()),MODELS[label],a.dtype,a.min_oracle_speedup,a.revisions.get(label),execution_policy(vars(a))) if path.is_file() else None
            admission[label]=result
            if result is not None or a.override_oracle_gate:admitted.append(label)
        labels=admitted
        if not labels:p.error("no model meets oracle gate; inspect measured ceiling before training")
    folder=a.output_dir or Path("logs/v26-scale-"+a.stage+"-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    tasks=make_tasks(a,folder,labels)
    if a.dry_run:
        print(json.dumps(dict(admission=admission,tasks=tasks),indent=2));return
    if folder.exists():p.error("run output directory already exists")
    fs=shutil.disk_usage(folder.parent if folder.parent.exists() else Path.cwd()).free/1024**3
    quota=quota_headroom()
    print(f"Storage filesystem free={fs:.2f} GiB; quota={quota}",flush=True)
    if a.min_headroom_gib and (fs<a.min_headroom_gib or quota and quota["headroom_gib"]<a.min_headroom_gib):
        p.error("storage preflight failed; free quota or use --min-headroom-gib after checking available storage")
    if quota is None:print("WARNING: user quota could not be determined; filesystem free is not user quota",flush=True)
    gpus=visible(inventory(),os.environ.get("CUDA_VISIBLE_DEVICES"))
    if a.gpus!=["auto"]:
        requested=set(map(int,a.gpus));gpus=[g for g in gpus if g["index"] in requested]
        if {g["index"] for g in gpus}!=requested:p.error("requested GPU not visible")
    free=[g for g in gpus if idle(g,a.max_idle_memory)]
    print("Idle visible physical GPUs:",[g["index"] for g in free],flush=True)
    if not free:p.error("no idle GPUs")
    folder.mkdir(parents=True)
    corpus=write_corpus(folder/"scale-corpus.jsonl",a.natural_jsonl) if a.stage not in ("oracle","retest") else None
    atomic_json(folder/"manifest.json",dict(stage=a.stage,models={l:MODELS[l] for l in labels},
        requested_models=a.models,seeds=a.seeds[:1] if a.stage in ("smoke","retest") else a.seeds,dtype=a.dtype,
        reused_checkpoint=str(a.reuse_checkpoint.resolve()) if a.reuse_checkpoint else None,revisions=a.revisions,execution_policy=execution_policy(vars(a)),oracle_admission=admission,oracle_override=a.override_oracle_gate,corpus=corpus,tasks=tasks,quota=quota))
    queued=list(tasks);running={};results={};available=list(free);blocked=set()
    def save():
        atomic_json(folder/"status.json",dict(stage=a.stage,queued=[t["name"] for t in queued],
            running=[dict(name=t["name"],gpu=g["index"]) for g,t in running.values()],
            results=list(results.values())))
    with cf.ThreadPoolExecutor(max_workers=len(free)) as pool:
        while queued or running:
            doomed=[t for t in queued if any(d in results and results[d]["status"]!="passed" for d in t["deps"])]
            for t in doomed:
                queued.remove(t);results[t["name"]]=dict(name=t["name"],status="skipped",reason="dependency failed")
            ready=[t for t in queued if all(d in results and results[d]["status"]=="passed" for d in t["deps"])]
            while ready and available:
                t=ready.pop(0);queued.remove(t);gpu=available.pop(0)
                print(f"START {t['name']} on GPU {gpu['index']}",flush=True)
                running[pool.submit(execute,(t["name"],t["cmd"]),gpu,folder,a.max_idle_memory,a.gpu_idle_grace)]=(gpu,t)
            save()
            if not running:
                if queued:
                    for t in queued:results[t["name"]]=dict(name=t["name"],status="skipped",reason="no idle GPU or dependency unavailable")
                    queued.clear()
                break
            done,_=cf.wait(running,return_when=cf.FIRST_COMPLETED)
            for future in done:
                gpu,t=running.pop(future)
                try:r=future.result()
                except Exception as exc:r=dict(name=t["name"],status="failed",reason=str(exc),gpu=gpu["index"])
                if r["status"]=="blocked":
                    blocked.add(gpu["index"])
                    if available or running:
                        queued.insert(0,t);print("REQUEUE",r,flush=True);continue
                else:available.append(gpu)
                if r["status"]=="passed" and t["artifact"] and not Path(t["artifact"]).is_file():
                    r.update(status="failed",reason="expected artifact missing")
                results[t["name"]]=r;print("END",r,flush=True)
            save()
    save();print("Results:",folder,flush=True)
    if len(results)!=len(tasks) or any(r["status"]!="passed" for r in results.values()):raise SystemExit(2)

if __name__=="__main__":main()
