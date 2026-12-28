"""V27 final staged launcher, respecting LRZ quota and visible idle GPUs."""
import argparse
import concurrent.futures as cf
import datetime
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from experiments.qwen.qwen_v26_scale_corpus import write_corpus
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.run_qwen_v26_scale_all import quota_headroom,MODELS
from experiments.qwen.run_qwen_v20_v21_all import inventory,visible,idle,execute
from experiments.qwen.qwen_v27_train import evaluation_cases

def audit(data,method,suite,repeats,minimum):
    c=data.get("config",{});s=data.get("summary",{}).get(method,{})
    rows=data.get("rows",[])
    if c.get("suite")!=suite or c.get("strict") or not s.get("all_exact") or not rows:return False
    if len(rows)!=s.get("completed") or len(rows)!=s.get("expected"):return False
    prompts={}
    for r in rows:
        q=r.get("question");rep=r.get("repeat")
        if not q or not isinstance(rep,int) or rep in prompts.setdefault(q,set()):return False
        prompts[q].add(rep);ref=r.get("baseline_ids")
        if not ref or r.get(method+"_ids")!=ref or not r.get(method+"_exact") or not r.get("baseline_exact"):return False
    if len(prompts)<minimum or any(len(v)<repeats for v in prompts.values()):return False
    if suite in ("pilot","confirmation") and not set(prompts)<={q for _,q,_ in evaluation_cases(suite)}:return False
    return True

def pilot_admission(data,label,dtype,cap,threshold,revision=None):
    e=data.get("environment",{});c=data.get("config",{});name=f"v27_{cap}"
    m=data.get("summary",{}).get(name,{})
    if (e.get("model")!=MODELS[label] or e.get("dtype")!=dtype or e.get("requested_revision")!=revision
        or c.get("experiment")!="eval" or c.get("horizon",0)<cap or c.get("tokens",0)<64
        or not e.get("checkpoint_sha256") or e.get("training_config",{}).get("teacher_tokens",0)<65536
        or not audit(data,name,"pilot",1,16) or not audit(data,"hf_greedy","pilot",1,16)
        or not audit(data,"v27_strict","pilot",1,16)
        or m.get("backend_failures",0)>0 or m.get("accepted",0)<=0 or m.get("guarded_accepted",0)<=0 or m.get("regressions")!=0
        or m.get("speedup",0)<threshold or (m.get("hf_interval") or {}).get("low",0)<threshold):return None
    return dict(cap=cap,speedup=m["speedup"],hf_interval=m["hf_interval"],checkpoint=e["checkpoint_sha256"],
        policy={k:c.get(k) for k in ("verify_backend","margin_factor","min_gain","query_interval","proposal_backend",
                                     "profile_contexts","profile_repeats","calibration_prompts","calibration_offset")})

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","diagnostic","pilot","full"],default="pilot")
    p.add_argument("--models",nargs="+",choices=list(MODELS),default=["2b"])
    p.add_argument("--gpus",nargs="+",default=["auto"]);p.add_argument("--python",default=sys.executable)
    p.add_argument("--dtype",choices=["bfloat16","float32"],default="bfloat16")
    p.add_argument("--revision",action="append",default=[],metavar="LABEL=SHA")
    p.add_argument("--seeds",nargs="+",type=int,default=[2701,2702,2703])
    p.add_argument("--horizon",type=int,choices=[16,32],default=32)
    p.add_argument("--caps",nargs="+",type=int)
    p.add_argument("--teacher-tokens",type=int);p.add_argument("--train-steps",type=int,default=2500)
    p.add_argument("--finetune-steps",type=int,default=1000);p.add_argument("--calibration-steps",type=int,default=400)
    p.add_argument("--batch-size",type=int,default=16);p.add_argument("--dim",type=int,default=256)
    p.add_argument("--shortlist",type=int,default=8192);p.add_argument("--teacher-stride",type=int,default=2)
    p.add_argument("--min-validation-examples",type=int,default=2000)
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512])
    p.add_argument("--profile-repeats",type=int,default=1);p.add_argument("--calibration-prompts",type=int,default=3)
    p.add_argument("--calibration-offset",type=int,default=12);p.add_argument("--margin-factor",type=float,default=2.)
    p.add_argument("--verify-backend",choices=["auto","original"],default="auto")
    p.add_argument("--proposal-backend",choices=["auto","eager","fused"],default="auto")
    p.add_argument("--query-interval",type=int,default=4);p.add_argument("--min-gain",type=float,default=1.05)
    p.add_argument("--pilot-run",type=Path);p.add_argument("--min-pilot-speedup",type=float,default=1.)
    p.add_argument("--override-pilot-gate",action="store_true")
    p.add_argument("--pilot-tokens",type=int,default=128);p.add_argument("--confirmation-tokens",type=int,default=256)
    p.add_argument("--confirmation-repeats",type=int,default=2);p.add_argument("--natural-jsonl")
    p.add_argument("--min-headroom-gib",type=float,default=3.)
    p.add_argument("--max-idle-memory",type=int,default=512);p.add_argument("--gpu-idle-grace",type=float,default=60.)
    p.add_argument("--output-dir",type=Path);p.add_argument("--dry-run",action="store_true")
    return p

def check_args(p,a):
    a.revisions={}
    if a.caps is None:a.caps=[16,32] if a.horizon==32 else [16]
    for item in a.revision:
        label,sep,sha=item.partition("=")
        if label not in MODELS or not sep or not re.fullmatch(r"[a-fA-F0-9]{40}",sha) or label in a.revisions:p.error("bad revision")
        a.revisions[label]=sha
    if (len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or min(a.caps)<1 or max(a.caps)>a.horizon
        or len(set(a.caps))!=len(a.caps) or min(a.profile_contexts)<4 or not 1<=a.calibration_prompts<=4
        or min(a.train_steps,a.finetune_steps,a.calibration_steps,a.batch_size,a.dim,a.shortlist,a.teacher_stride,
               a.min_validation_examples,a.profile_repeats,a.query_interval,a.pilot_tokens,a.confirmation_tokens,a.confirmation_repeats)<1
        or a.calibration_offset<0 or a.max_idle_memory<0 or not all(math.isfinite(x) and x>=0 for x in
            (a.min_headroom_gib,a.gpu_idle_grace,a.margin_factor,a.min_gain,a.min_pilot_speedup))
        or a.margin_factor<1 or a.min_gain<1 or a.min_pilot_speedup<1):
        p.error("invalid V27 launcher parameters")
    if a.teacher_tokens is None:a.teacher_tokens=4096 if a.stage=="smoke" else 65536 if a.stage=="pilot" else 262144
    if a.teacher_tokens<1:p.error("invalid teacher token budget")
    if a.stage=="pilot" and (a.teacher_tokens<65536 or a.pilot_tokens<64):p.error("pilot needs >=65536 teacher tokens and >=64 evaluation tokens")
    if a.stage=="full" and (a.teacher_tokens<262144 or len(a.seeds)<3 or len(a.caps)!=1 or a.confirmation_repeats<2 or a.confirmation_tokens<128):
        p.error("full requires >=262144 tokens, >=3 seeds, one preselected --caps, >=2 repeats and >=128 eval tokens")
    if a.stage=="full" and not a.pilot_run and not a.override_pilot_gate:p.error("full requires --pilot-run or explicit --override-pilot-gate")
    if a.natural_jsonl and not Path(a.natural_jsonl).is_file():p.error("natural JSONL not found")

def make_tasks(a,folder,labels):
    tasks=[];smoke=a.stage=="smoke"
    def add(name,cmd,deps=(),artifact=None):tasks.append(dict(name=name,cmd=cmd,deps=list(deps),artifact=str(artifact) if artifact else None))
    for label in labels:
        common=[a.python,"-u","run_qwen_v27.py","--gpu","0","--model",MODELS[label],"--dtype",a.dtype,
                "--horizon",str(a.horizon),"--caps",*map(str,a.caps),"--profile-contexts",*map(str,[64] if smoke else a.profile_contexts),
                "--profile-repeats",str(a.profile_repeats),"--calibration-prompts",str(1 if smoke else a.calibration_prompts),
                "--calibration-offset",str(0 if smoke else a.calibration_offset),"--margin-factor",str(a.margin_factor),
                "--verify-backend",a.verify_backend,"--proposal-backend",a.proposal_backend,"--query-interval",str(a.query_interval),
                "--min-gain",str(a.min_gain),"--oracle-widths",*map(str,[4,8,16] if a.horizon==16 else [4,8,16,32])]
        if label in a.revisions:common+=["--model-revision",a.revisions[label]]
        if a.stage in ("smoke","diagnostic","pilot"):
            name=label+"-oracle";out=folder/(name+".json")
            add(name,common+["--experiment","oracle","--suite","ceiling","--limit",str(1 if smoke else 3),
                "--tokens",str(32 if smoke else 64),"--repeats",str(1 if smoke else 2),
                "--fractions",*map(str,[0.,.5,1.] if smoke else [0.,.25,.5,.75,1.]),"--output",str(out)],artifact=out)
        if a.stage=="diagnostic":continue
        for seed in a.seeds if a.stage=="full" else a.seeds[:1]:
            stem=f"{label}-seed{seed}";checkpoint=folder/(stem+"-latent.pt");training=stem+"-train"
            add(training,common+["--experiment","train","--seed",str(seed),"--checkpoint",str(checkpoint),
                "--teacher-tokens",str(a.teacher_tokens),"--train-steps",str(50 if smoke else a.train_steps),
                "--finetune-steps",str(25 if smoke else a.finetune_steps),"--calibration-steps",str(25 if smoke else a.calibration_steps),
                "--batch-size",str(a.batch_size),"--dim",str(a.dim),"--shortlist",str(a.shortlist),"--teacher-stride",str(a.teacher_stride),
                "--min-validation-examples",str(1 if smoke else a.min_validation_examples),
                "--corpus-file",str(folder/"scale-corpus.jsonl")],artifact=checkpoint)
            for suite,limit,tokens,repeats in ([("fast",2,32,1),("pilot",2,32,1)] if smoke else
                [("pilot",16,a.pilot_tokens,1),("fast",50,64,1)] if a.stage=="pilot" else
                [("fast",50,64,1),("confirmation",50,a.confirmation_tokens,a.confirmation_repeats)]):
                name=stem+"-"+suite;out=folder/(name+".json")
                add(name,common+["--experiment","eval","--seed",str(seed),"--checkpoint",str(checkpoint),
                    "--suite",suite,"--limit",str(limit),"--tokens",str(tokens),"--repeats",str(repeats),"--output",str(out)],
                    (training,),out)
    return tasks

def main():
    p=parser();a=p.parse_args();check_args(p,a)
    labels=list(dict.fromkeys(a.models));admission={}
    if a.stage=="full" and a.pilot_run:
        admitted=[]
        policy={k:getattr(a,k) for k in ("verify_backend","margin_factor","min_gain","query_interval","proposal_backend",
                                     "profile_contexts","profile_repeats","calibration_prompts","calibration_offset")}
        for label in labels:
            candidates=[]
            for path in sorted(a.pilot_run.glob(label+"-seed*-pilot.json")):
                d=json.loads(path.read_text());r=pilot_admission(d,label,a.dtype,a.caps[0],a.min_pilot_speedup,a.revisions.get(label))
                if r and r["policy"]==policy and d["config"].get("horizon")==a.horizon:
                    # Full FastEval-50 must be exact on the same pilot checkpoint.
                    accuracy=path.with_name(path.name.replace("-pilot.json","-fast.json"))
                    if accuracy.is_file():
                        acc=json.loads(accuracy.read_text());m=acc["summary"].get(f"v27_{a.caps[0]}",{})
                        if (acc["environment"].get("checkpoint_sha256")==r["checkpoint"] and audit(acc,f"v27_{a.caps[0]}","fast",1,50)
                              and m.get("regressions")==0 and m.get("accuracy") is not None and m["accuracy"]>=m["baseline_accuracy"]):candidates.append(r)
            admission[label]=candidates
            if candidates or a.override_pilot_gate:admitted.append(label)
        labels=admitted
        if not labels:p.error("no model/cap passed the matched pilot gate; inspect exactness, acceptance and speed before full training")
    folder=a.output_dir or Path("logs/v27-"+a.stage+"-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    tasks=make_tasks(a,folder,labels)
    if a.dry_run:print(json.dumps(dict(admission=admission,tasks=tasks),indent=2));return
    if folder.exists():p.error("run output directory already exists")
    fs=shutil.disk_usage(folder.parent if folder.parent.exists() else Path.cwd()).free/1024**3;quota=quota_headroom()
    print(f"Storage free={fs:.2f} GiB quota={quota}",flush=True)
    if a.min_headroom_gib and (fs<a.min_headroom_gib or quota and quota["headroom_gib"]<a.min_headroom_gib):
        p.error("storage preflight failed; check quota and cached model sizes")
    if quota is None:print("WARNING: user quota unknown",flush=True)
    gpus=visible(inventory(),os.environ.get("CUDA_VISIBLE_DEVICES"))
    if a.gpus!=["auto"]:
        requested=set(map(int,a.gpus));gpus=[g for g in gpus if g["index"] in requested]
        if {g["index"] for g in gpus}!=requested:p.error("requested GPU not visible")
    free=[g for g in gpus if idle(g,a.max_idle_memory)]
    print("Idle visible physical GPUs:",[g["index"] for g in free],flush=True)
    if not free:p.error("no idle GPUs")
    folder.mkdir(parents=True);corpus=write_corpus(folder/"scale-corpus.jsonl",a.natural_jsonl) if a.stage!="diagnostic" else None
    atomic_json(folder/"manifest.json",dict(stage=a.stage,models={l:MODELS[l] for l in labels},
        seeds=a.seeds if a.stage=="full" else a.seeds[:1],caps=a.caps,horizon=a.horizon,
        dtype=a.dtype,teacher_tokens=a.teacher_tokens,revisions=a.revisions,corpus=corpus,tasks=tasks,
        pilot_admission=admission,pilot_override=a.override_pilot_gate,quota=quota))
    queued=list(tasks);running={};results={};available=list(free)
    def save():atomic_json(folder/"status.json",dict(stage=a.stage,queued=[t["name"] for t in queued],
        running=[dict(name=t["name"],gpu=g["index"]) for g,t in running.values()],results=list(results.values())))
    with cf.ThreadPoolExecutor(max_workers=len(free)) as pool:
        while queued or running:
            doomed=[t for t in queued if any(d in results and results[d]["status"]!="passed" for d in t["deps"])]
            for t in doomed:queued.remove(t);results[t["name"]]=dict(name=t["name"],status="skipped",reason="dependency failed")
            ready=[t for t in queued if all(d in results and results[d]["status"]=="passed" for d in t["deps"])]
            while ready and available:
                t=ready.pop(0);queued.remove(t);gpu=available.pop(0)
                print(f"START {t['name']} on GPU {gpu['index']}",flush=True)
                running[pool.submit(execute,(t["name"],t["cmd"]),gpu,folder,a.max_idle_memory,a.gpu_idle_grace)]=(gpu,t)
            save()
            if not running:
                for t in queued:results[t["name"]]=dict(name=t["name"],status="skipped",reason="no idle GPU or unavailable dependency")
                queued.clear();break
            done,_=cf.wait(running,return_when=cf.FIRST_COMPLETED)
            for future in done:
                gpu,t=running.pop(future)
                try:r=future.result()
                except Exception as exc:r=dict(name=t["name"],status="failed",reason=str(exc),gpu=gpu["index"])
                if r["status"]=="blocked" and (available or running):
                    queued.insert(0,t);print("REQUEUE",r,flush=True);continue
                if r["status"]!="blocked":available.append(gpu)
                if r["status"]=="passed" and t["artifact"] and not Path(t["artifact"]).is_file():
                    r.update(status="failed",reason="expected artifact missing")
                results[t["name"]]=r;print("END",r,flush=True)
            save()
    save();print("Results:",folder,flush=True)
    if len(results)!=len(tasks) or any(r["status"]!="passed" for r in results.values()):raise SystemExit(2)

if __name__=="__main__":main()
