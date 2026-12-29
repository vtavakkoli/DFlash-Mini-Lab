"""V27.4: budgeted recovery, same-proposal controls and precision/traffic diagnostics."""
import argparse
from collections import Counter
import os
import subprocess
from experiments.qwen.qwen_v274_policy import estimate_survival,build_plans,scheduled_round,diagnose
import hashlib
import json
import random
import time
from pathlib import Path
from experiments.qwen.qwen_v273_ablation import decode,chunk_round,paired
from experiments.qwen.qwen_v272_cases import cases,repetition
from experiments.qwen.qwen_v24_train import atomic_json

SUITES=("fast","confirmation","longform")
MODES=("full","checkpoint","record_replay","chunk4","chunk8","adaptive")

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","confirm"],default="smoke")
    p.add_argument("--model",default="Qwen/Qwen3.5-2B");p.add_argument("--model-revision")
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--seed",type=int,default=27301)
    p.add_argument("--suites",nargs="+",choices=SUITES,default=list(SUITES))
    p.add_argument("--repeats",type=int);p.add_argument("--limit",type=int)
    p.add_argument("--confirmation-tokens",type=int,default=512)
    p.add_argument("--longform-tokens",type=int,default=1024)
    p.add_argument("--fast-tokens",type=int,default=64)
    p.add_argument("--widths",nargs="+",type=int,default=[8,32],choices=[8,32])
    p.add_argument("--checkpoint-budget-mb",type=int,default=1024)
    p.add_argument("--adaptive-budget-mb",type=int,default=144)
    p.add_argument("--methods",nargs="+",help="Prespecified subset; baseline always required")
    p.add_argument("--profile-only",action="store_true")
    p.add_argument("--output-dir",type=Path,required=True)
    return p

def summaries(rows,names,expected):
    result={}
    for name in names:
        ms=[r["methods"][name] for r in rows if name in r["methods"]]
        valid=[x for x in ms if x.get("seconds",0)>0]
        seconds=sum(x["seconds"] for x in valid)
        errors=[x.get("error") for x in ms if x.get("error")]
        phases=Counter()
        for x in valid:phases.update(x.get("phase_seconds",{}))
        result[name]=dict(completed=len(valid),expected=expected,
            all_exact=len(valid)==expected and all(x.get("exact") for x in valid),
            tps=sum(x["tokens"] for x in valid)/seconds if seconds else None,
            speed_vs_greedy=paired(rows,name,"baseline",expected),
            proposed=sum(x.get("proposed",0) for x in valid),accepted=sum(x.get("accepted",0) for x in valid),
            partial_rounds=sum(x.get("partial_rounds",0) for x in valid),
            peak_record_bytes=max((x.get("peak_record_bytes",0) for x in valid),default=0),
            peak_allocated_delta_bytes=max((x.get("peak_allocated_delta_bytes",0) for x in valid),default=0),
            backend_failures=sum(x.get("backend_failures",0) for x in valid),
            numerical_mismatches=sum(x.get("numerical_mismatches",0) for x in valid),
            logical_record_write_bytes=sum(x.get("record_write_bytes",0) for x in valid),
            logical_record_restore_read_bytes=sum(x.get("record_restore_read_bytes",0) for x in valid),
            phase_seconds=dict(phases),
            peak_allocated_bytes=max((x.get("peak_allocated_bytes",0) for x in valid),default=0),
            peak_reserved_bytes=max((x.get("peak_reserved_bytes",0) for x in valid),default=0),
            accuracy=sum(x.get("correct",False) for x in valid)/len(valid) if valid and all("correct" in x for x in valid) else None,
            errors=list(dict.fromkeys(errors)))
    pairs={}
    for width in (8,32):
        cp=f"checkpoint_w{width}"
        if cp in names:
            for other in ("full","record_replay","chunk4","chunk8"):
                name=f"{other}_w{width}"
                if name in names:
                    pairs[f"{cp}_vs_{name}"]=paired(rows,cp,name,expected,True)
        adaptive=f"adaptive_w{width}"
        if adaptive in names:
            for other in ("checkpoint","chunk4","chunk8","record_replay"):
                name=f"{other}_w{width}"
                if name in names:pairs[f"{adaptive}_vs_{name}"]=paired(rows,adaptive,name,expected,True)
    return dict(methods=result,matched_recovery=pairs)

def main():
    p=parser();a=p.parse_args()
    a.repeats=a.repeats if a.repeats is not None else (1 if a.stage=="smoke" else 2)
    a.limit=a.limit if a.limit is not None else (2 if a.stage=="smoke" else 0)
    if a.repeats<1 or a.limit<0 or min(a.confirmation_tokens,a.longform_tokens,a.fast_tokens,a.checkpoint_budget_mb,a.adaptive_budget_mb)<1:p.error("invalid limits")
    a.width=32;a.checkpoint_max_width=32;a.checkpoint_mode="auto";a.checkpoint_memory_guard=True
    a.profile_widths=[2,4,8,16,24,32];a.profile_contexts=[64] if a.stage=="smoke" else [64,512,2048]
    a.profile_repeats=1 if a.stage=="smoke" else 2;a.calibration_prompts=1 if a.stage=="smoke" else 3
    a.calibration_offset=2 if a.stage=="smoke" else 12;a.continuation_steps=3;a.verify_backend="auto"
    a.collect_precision_diagnostics=True
    all_names=["baseline","hf_greedy"]+[f"{m}_w{w}" for w in sorted(set(a.widths)) for m in MODES]
    names=list(dict.fromkeys(a.methods or all_names))
    if "baseline" not in names or any(x not in all_names for x in names):p.error("invalid --methods; baseline required")
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.qwen.run_qwen_v20 import make_snapshotter
    from experiments.qwen.qwen_v24_decode import TargetForward
    from experiments.qwen.qwen_v271_verify import profile,Verifier
    from experiments.qwen.qwen_v26_scale_cuda import greedy
    from experiments.qwen.run_qwen_v272 import resolved_revision
    from experiments.qwen.run_qwen_v16 import correct
    a.output_dir.mkdir(parents=True,exist_ok=False)
    threads=int(os.environ.get("OMP_NUM_THREADS","1"))
    torch.set_num_threads(max(1,threads));torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed);device=torch.device("cuda",a.gpu);torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.model_revision)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.model_revision,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id;eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:eos.add(tok.eos_token_id)
    if not eos:raise ValueError("EOS-aware evaluation requires EOS IDs")
    sync=lambda:torch.cuda.synchronize(device)
    def encode(q,chat=True,fast=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([dict(role="user",content=q+(" Answer with only the answer, no explanation." if fast else ""))],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return tok(q,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        return tok(q,return_tensors="pt").input_ids.to(device)
    raw=TargetForward(model,device,False,False);rng=random.Random(a.seed)
    with torch.inference_mode():
        snapshot=make_snapshotter(model,encode("Independent recurrent-state calibration."),"auto")
        path=a.output_dir/"verification.profile.json"
        report,dispatch,cp=profile(model,tok,device,snapshot,a,encode,lambda d:atomic_json(path,d))
        atomic_json(path,report)
        atomic_json(a.output_dir/"precision.diagnostics.json",diagnose(report))
        full_widths={int(x) for x in report["selected"]};cp_widths=set(cp.widths)
        policies={};skipped={};plans={}
        calibration=None
        if cp_widths and any(n.startswith("adaptive") for n in names) and not a.profile_only:
            from experiments.qwen.qwen_v27_verify import CALIBRATION
            calibration=estimate_survival(raw,encode,eos,list(CALIBRATION)[:4],tokens=96 if a.stage=="confirm" else 32)
            plans=build_plans(report,cp_widths,32,a.adaptive_budget_mb*1024**2,calibration)
        atomic_json(a.output_dir/"adaptive.policy.json",dict(calibration=calibration,plans=plans,
            budget_bytes=a.adaptive_budget_mb*1024**2,note="Frozen calibration-only schedule; held-out references never select a plan."))
        for w in sorted(set(a.widths)):
            common=full_widths&cp_widths
            # Prefer common widths; otherwise retain a valid same-kernel
            # ablation, explicitly not a conventional full-vs-checkpoint test.
            allowed=common if w in common else cp_widths
            for mode in MODES:
                name=f"{mode}_w{w}"
                if name not in names:continue
                if mode=="adaptive" and (not plans or not any(any(c>1 for c in p["widths"]) for p in plans.values())):
                    skipped[name]="no admitted checkpoint schedule within budget";continue
                if mode=="full" and w in full_widths and w not in common:
                    # Numerically admitted standalone no-checkpoint control.
                    # Never label it matched if checkpoint has no valid cap.
                    policies[name]=(mode,w,sorted(full_widths));continue
                if w not in allowed or (mode=="full" and w not in common):
                    skipped[name]="cap not admitted for matched recovery";continue
                if mode.startswith("chunk") and int(mode[5:]) not in cp_widths:
                    skipped[name]="chunk cap not admitted";continue
                policies[name]=(mode,w,sorted(allowed))
        try:commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):commit=None
        env=dict(model=a.model,dtype=a.dtype,seed=a.seed,seed_scope="evaluation order; no neural training",
            revision=getattr(model.config,"_commit_hash",None) or resolved_revision(a.model,a.model_revision),
            gpu=torch.cuda.get_device_name(device),torch=str(torch.__version__),transformers=transformers.__version__,
            cuda=torch.version.cuda,eos_ids=sorted(eos),full_widths=sorted(full_widths),checkpoint_widths=sorted(cp_widths),
            policies=policies,skipped=skipped,checkpoint_budget_mb=a.checkpoint_budget_mb,stage=a.stage,repeats=a.repeats,methods=names,commit=commit,
            cpu_threads=threads,cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
            adaptive_budget_mb=a.adaptive_budget_mb,protocol="v274")
        atomic_json(a.output_dir/"environment.json",env)
        print("V27.4 policies",policies,"unsupported",skipped,flush=True)
        if a.profile_only:return
        def run(name,prompt,n):
            if name=="baseline":return greedy(raw,prompt,n,eos,sync)
            if name=="hf_greedy":
                ids=torch.tensor([prompt],device=device);sync();t=time.perf_counter()
                out=model.generate(input_ids=ids,do_sample=False,num_beams=1,use_cache=True,max_new_tokens=n,
                    eos_token_id=sorted(eos),pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else min(eos))
                sync();y=out[0,len(prompt):].tolist()
                return y,dict(seconds=time.perf_counter()-t,tokens=len(y))
            mode,w,allowed=policies[name]
            verifier=Verifier(snapshot,dispatch,report["selected"],cp)
            def route(cache,block,f,s):
                if mode=="full":
                    return verifier.round(cache,block,f,"full",clock=lambda:(s(),time.perf_counter())[1],sync=s)
                if mode=="checkpoint":return cp.round(cache,block,s)
                if mode=="record_replay":return cp.round(cache,block,s,replay_forward=f)
                if mode=="adaptive":return scheduled_round(cache,block,f,cp.round,plans[len(block)]["widths"],s)
                return chunk_round(cache,block,f,cp.round,cp_widths,int(mode[5:]),s)
            return decode(raw,prompt,n,eos,route,allowed,w,sync)
        # Disjoint warmup. No teacher forcing or reference proposals.
        warm=encode("Describe a simple notebook used to record observations.")[0].tolist()
        for name in [n for n in names if n in ("baseline","hf_greedy") or n in policies]:
            try:run(name,warm,16)
            except Exception as exc:print("Warmup",name,type(exc).__name__,str(exc)[:180],flush=True)
        for suite in a.suites:
            tasks=list(enumerate(cases(suite)))
            if a.limit:
                # Cover distinct task families first for a meaningful smoke.
                seen=set();first=[];rest=[]
                for item in tasks:
                    topic=item[1][0]
                    (first if topic not in seen else rest).append(item);seen.add(topic)
                tasks=(first+rest)[:a.limit]
            n=getattr(a,suite+"_tokens")
            if a.stage=="smoke":n=min(n,64)
            rows=[];expected=len(tasks)*a.repeats;started=time.monotonic()
            outpath=a.output_dir/(suite+".json")
            for rep in range(a.repeats):
                order=list(tasks);rng.shuffle(order)
                for idx,(topic,q,answer) in order:
                    prompt=encode(q,True,suite=="fast")[0].tolist()
                    reference,_=greedy(raw,prompt,n,eos,sync)
                    row=dict(prompt_id=f"{suite}-{idx}",topic=topic,question=q,repeat=rep,prompt_ids=prompt,
                        max_tokens=n,reference_ids=reference,repetition=repetition(reference,eos,n),methods={})
                    methods=list(names);rng.shuffle(methods)
                    for name in methods:
                        if name in skipped:
                            row["methods"][name]=dict(error=skipped[name],exact=False);continue
                        try:
                            sync();before=torch.cuda.memory_allocated(device);torch.cuda.reset_peak_memory_stats(device)
                            y,m=run(name,prompt,n);sync()
                            m.update(ids=y,exact=y==reference,peak_allocated_delta_bytes=max(0,torch.cuda.max_memory_allocated(device)-before),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                            if y!=reference:
                                offset=next((i for i,(x,z) in enumerate(zip(y,reference)) if x!=z),min(len(y),len(reference)))
                                m["first_mismatch"]=dict(offset=offset,expected=reference[offset] if offset<len(reference) else None,
                                    actual=y[offset] if offset<len(y) else None)
                            if answer is not None:m["correct"]=bool(correct(tok.decode(y,skip_special_tokens=True),answer))
                            row["methods"][name]=m
                        except Exception as exc:
                            row["methods"][name]=dict(exact=False,error=f"{type(exc).__name__}: {str(exc)[:400]}")
                            print(name,row["methods"][name]["error"],flush=True)
                            if "out of memory" in str(exc).lower():torch.cuda.empty_cache()
                    rows.append(row)
                    summary=summaries(rows,names,expected)
                    strata={}
                    if len(rows)==expected:
                        for label in ("low","medium","high","eos_terminated","length_limited"):
                            group=[r for r in rows if r["repetition"]["stratum"]==label or r["repetition"].get(label,False)]
                            if group:strata[label]=dict(rows=len(group),summary=summaries(group,names,len(group)))
                    atomic_json(outpath,dict(environment=env,suite=suite,expected=expected,rows=rows,summary=summary,strata=strata))
                    elapsed=time.monotonic()-started
                    observed={k:sum(bool(r["methods"].get(k,{}).get("exact")) for r in rows) for k in names}
                    print(f"{suite} {len(rows)}/{expected} ETA={elapsed*(expected-len(rows))/len(rows):.0f}s "
                          +" ".join(f"{k}:{observed[k]}/{len(rows)} exact" for k in names),flush=True)
            print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":main()
