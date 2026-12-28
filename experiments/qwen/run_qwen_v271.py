"""V27.1: V26 retrieval/transactions + V27 predictor; matched independent audits."""
import argparse
import collections
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.qwen_v271_verify import profile,Verifier

TRAIN=("Introduce the techniques of growing herbs in containers.", "Describe the operation of a hand loom.",
       "Explain the relationship between musical instruments and resonance.", "Write a guide to maintaining a bicycle.",
       "Describe how a small bakery organizes its daily production.", "Explain the features of desert vegetation.")
CAL=("Describe a method for organizing a collection of books.", "Explain why bread dough rises.",
     "Discuss the structure of a traditional waterwheel.", "Describe a routine for caring for a houseplant.",
     "Explain the different types of bridges.", "Write an introduction to map reading.")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","diagnostic","screen","confirm"],default="screen")
    p.add_argument("--model",default="Qwen/Qwen3.5-2B");p.add_argument("--model-revision")
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--dtype",choices=["bfloat16","float32"],default="bfloat16")
    p.add_argument("--checkpoint");p.add_argument("--allow-dtype-transfer",action="store_true")
    p.add_argument("--seed",type=int,default=2701);p.add_argument("--horizon",type=int,choices=[16,32],default=32)
    p.add_argument("--retrieval-width",type=int,default=128,help="Local retrieval block cap (independent of neural horizon)")
    p.add_argument("--profile-widths",nargs="+",type=int,default=[2,3,4,5,6,7,8,9,12,16,17,18,20,24,32,64,128])
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512,2048])
    p.add_argument("--profile-repeats",type=int,default=2);p.add_argument("--calibration-prompts",type=int,default=3)
    p.add_argument("--calibration-offset",type=int,default=12);p.add_argument("--continuation-steps",type=int,default=3)
    p.add_argument("--verify-backend",choices=["auto","original"],default="auto")
    p.add_argument("--checkpoint-mode",choices=["auto","off"],default="auto")
    p.add_argument("--checkpoint-max-width",type=int,default=9);p.add_argument("--checkpoint-budget-mb",type=int,default=256)
    p.add_argument("--retrieval-prompts",type=int,default=6);p.add_argument("--retrieval-tokens",type=int,default=512)
    p.add_argument("--query-interval",type=int,default=4);p.add_argument("--min-gain",type=float,default=1.05)
    p.add_argument("--proposal-repeats",type=int,default=8)
    p.add_argument("--oracle-tokens",type=int,default=128);p.add_argument("--legacy-tokens",type=int,default=512)
    p.add_argument("--confirmation-tokens",type=int,default=256);p.add_argument("--confirmation-repeats",type=int,default=2)
    p.add_argument("--output-dir",required=True,type=Path)
    return p


def check_args(p,a):
    a.width=max(a.horizon+1,a.retrieval_width);a.last_logits=False;a.sync_phases=False;a.explore_neural=0;a.explore_retrieval=0
    if a.stage=="smoke":
        a.profile_widths=[2,4,8];a.profile_contexts=[64];a.profile_repeats=1
        a.calibration_prompts=1;a.calibration_offset=2;a.retrieval_prompts=1;a.retrieval_tokens=32
    if (not 2<=min(a.profile_widths)<=max(a.profile_widths)<=a.width<=128
        or not 2<=a.retrieval_width<=128 or min(a.profile_contexts)<4 or not 1<=a.calibration_prompts<=4 or not 1<=a.retrieval_prompts<=len(TRAIN)
        or min(a.profile_repeats,a.continuation_steps,a.checkpoint_max_width,a.checkpoint_budget_mb,a.retrieval_tokens,
               a.query_interval,a.proposal_repeats,a.oracle_tokens,a.legacy_tokens,a.confirmation_tokens,a.confirmation_repeats)<1
        or not math.isfinite(a.min_gain) or a.min_gain<1 or a.calibration_offset<0):
        p.error("invalid V27.1 configuration")
    if a.checkpoint and not Path(a.checkpoint).is_file():p.error("checkpoint does not exist")
    if a.stage=="confirm" and (not a.checkpoint or a.confirmation_repeats<2 or a.confirmation_tokens<128):
        p.error("confirmation requires a checkpoint, >=2 repeats and >=128 tokens")


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def summarize(rows,names,expected,suite):
    from experiments.qwen.run_qwen_v24 import paired_interval
    summary={}
    for name in names:
        group=[r for r in rows if r.get(name,{}).get("seconds") is not None]
        if not group:
            summary[name]=dict(completed=0,expected=expected,all_exact=False);continue
        seconds=sum(r[name]["seconds"] for r in group)
        exact=len(group)==expected and all(r.get(name+"_exact") and r.get("baseline_exact")
              and r.get(name+"_ids")==r.get("reference_ids") and r.get("baseline_ids")==r.get("reference_ids")
              and bool(r.get("reference_ids")) for r in group)
        hf=exact and all(r.get("hf_greedy_exact") and r.get("hf_greedy_ids")==r.get("reference_ids") for r in group)
        ci=paired_interval(group,name) if exact else None
        hci=paired_interval(group,name,"hf_greedy") if hf else None
        c=collections.Counter();sources=collections.defaultdict(collections.Counter);phase=collections.Counter()
        for r in group:
            m=r[name]
            for k in ("target_calls","accepted","proposed","replay_tokens","checkpoint_commits","replay_tokens_avoided",
                      "screened_commits","backend_failures","numerical_mismatches"):
                c[k]+=m.get(k) or 0
            phase.update(m.get("phase_seconds",{}))
            for source,stats in m.get("sources",{}).items():
                sources[source].update(stats)
                for k in ("replay_tokens","checkpoint_commits","replay_tokens_avoided","screened_commits",
                          "backend_failures","numerical_mismatches","forced_probes"):c[k]+=stats.get(k,0)
        baseline_calls=sum(r["baseline"].get("target_calls",0) for r in group)
        acc=[r for r in group if r.get("baseline_correct") is not None]
        regressions=sum(bool(r["baseline_correct"] and not r.get(name+"_correct")) for r in acc)
        eligible=bool(suite=="confirmation" and name.startswith("v271_") and exact and hf
            and expected>=100 and len({r["question"] for r in group})==50 and ci and ci["clusters"]>=10
            and ci["low"]>1 and hci and hci["low"]>1 and c["screened_commits"]>0 and 0<c["target_calls"]<baseline_calls
            and not (c["backend_failures"] or c["numerical_mismatches"] or c["forced_probes"]))
        if name=="hf_greedy":c["target_calls"]=None
        summary[name]=dict(completed=len(group),expected=expected,all_exact=exact,
            tps=sum(r[name]["tokens"] for r in group)/max(seconds,1e-12),seconds=seconds,
            speedup=sum(r["baseline"]["seconds"] for r in group)/max(seconds,1e-12),
            interval=ci,hf_interval=hci,**dict(c),baseline_target_calls=baseline_calls,
            acceptance=c["accepted"]/max(1,c["proposed"]),sources={k:dict(v) for k,v in sources.items()},
            phase_seconds=dict(phase),accuracy=sum(bool(r.get(name+"_correct")) for r in acc)/len(acc) if acc else None,
            baseline_accuracy=sum(bool(r["baseline_correct"]) for r in acc)/len(acc) if acc else None,
            regressions=regressions,diagnostics_only=suite!="confirmation",
            independent_speed_screen=eligible,two_x_speed_screen=bool(eligible and ci["low"]>=2 and hci["low"]>=2))
    return summary


def main():
    p=parser();a=p.parse_args();check_args(p,a)
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.qwen.run_qwen_v20 import make_snapshotter
    from experiments.qwen.run_qwen_v15 import Drafter,PROMPTS
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v19 import first_mismatch
    from experiments.qwen.qwen_v27_train import load,evaluation_cases
    from experiments.qwen.qwen_v24_decode import TargetForward
    from experiments.qwen.qwen_v26_scale_cuda import greedy
    from experiments.qwen.qwen_v26_scale_oracle import benchmark,oracle_cases
    from experiments.qwen.qwen_v24_train import calibrate_retrieval
    from experiments.qwen.qwen_v26_checkpoint import PrefixCostTable
    from experiments.qwen.qwen_v26_inference import Runtime
    from experiments.qwen.qwen_v26_decode import decode
    a.output_dir.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda",a.gpu);torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.model_revision)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.model_revision,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id;eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:eos.add(tok.eos_token_id)
    sync=lambda:torch.cuda.synchronize(device)
    def encode(q,chat=True,fast=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([dict(role="user",content=q+(" Answer with only the answer, no explanation." if fast else ""))],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return tok(q,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        return tok(q,return_tensors="pt").input_ids.to(device)
    raw=TargetForward(model,device,False,False)
    with torch.inference_mode():
        snap=make_snapshotter(model,encode("Cached sequential timing check."),"auto")
        path=a.output_dir/"verification.profile.json"
        report,dispatch,cp=profile(model,tok,device,snap,a,encode,lambda d:atomic_json(path,d))
        atomic_json(path,report)
        table=PrefixCostTable(report);full_table=PrefixCostTable(report,checkpoint=False)
        verifier=Verifier(snap,dispatch,report["selected"],cp)
        payload=net=runtime=None
        if a.checkpoint and a.stage!="diagnostic":
            la=copy.copy(a)
            if a.allow_dtype_transfer:
                meta=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
                la.dtype=meta["dtype"];del meta
            payload,net=load(model,device,la)
            runtime=Runtime(net,dict(h=payload["probe_h"],a=payload["probe_a"]),device,sorted(table.widths),
                enable=True,allow_graph=True,repeats=a.proposal_repeats)
        env=dict(model=a.model,dtype=a.dtype,model_revision=getattr(model.config,"_commit_hash",None),
            requested_revision=a.model_revision,gpu=torch.cuda.get_device_name(device),torch=str(torch.__version__),
            transformers=transformers.__version__,cuda=torch.version.cuda,checkpoint_sha256=digest(a.checkpoint) if payload else None,
            checkpoint_training_dtype=payload["dtype"] if payload else None,dtype_transfer=bool(payload and payload["dtype"]!=a.dtype),
            training_metrics=payload["metrics"] if payload else None,selected=report["selected"],checkpoint_widths=sorted(cp.widths),
            proposal_runtime=runtime.report() if runtime else None)
        cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
        atomic_json(a.output_dir/"environment.json",env)
        drafter=Drafter();prior={};vocab=payload["vocab"] if payload else []
        if a.stage!="diagnostic":
            parts=[]
            for label,texts in (("train",TRAIN),("calibration",CAL)):
                seq=[]
                for i,q in enumerate(texts[:a.retrieval_prompts]):
                    prompt=encode(q,chat=i%2==0)[0].tolist()
                    y,_=greedy(raw,prompt,a.retrieval_tokens,eos if i%2==0 else set(),sync)
                    seq.append((prompt,y));print(f"Retrieval {label} {i+1}/{a.retrieval_prompts} tokens={len(y)}",flush=True)
                parts.append(seq)
            prior,train=calibrate_retrieval(parts[1],parts[0],a.width)
            for prompt,y in train:drafter.observe(prompt+y)
            atomic_json(a.output_dir/"retrieval.json",dict(train=parts[0],calibration=parts[1],prior=prior,
                         note="Disjoint frozen retrieval calibration; no evaluation reference tokens."))
            env["retrieval_sha256"]=digest(a.output_dir/"retrieval.json")
        def evaluate(suite,tasks,tokens,repeats,specs=None):
            specs=specs or {}
            names=["baseline","hf_greedy",*specs] if suite=="oracle" else ["baseline","hf_greedy","v271_local"]
            if suite!="oracle" and runtime is not None:
                names+=["v271_latent","v271_hybrid"]
                if suite in ("pilot","legacy"):names+=["v271_hybrid_full"]
            if suite=="oracle" and not specs:print("No admitted oracle route. Baseline only.",flush=True)
            rows=[];expected=len(tasks)*repeats;started=time.monotonic()
            es=set() if suite=="legacy" else eos
            def run(name,prompt,n,truth=None):
                if name=="baseline":return greedy(raw,prompt,n,es,sync)
                if name=="hf_greedy":
                    ids=torch.tensor([prompt],device=device);sync();t=time.perf_counter()
                    out=model.generate(input_ids=ids,do_sample=False,num_beams=1,use_cache=True,max_new_tokens=n,
                        eos_token_id=sorted(es) or None,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else min(eos,default=0))
                    sync();y=out[0,len(prompt):].tolist()
                    return y,dict(seconds=time.perf_counter()-t,tokens=len(y),target_calls=None)
                if name in specs:
                    mode,w,f=specs[name];allowed=cp.widths if mode=="checkpoint" else verifier.selected
                    return benchmark(TargetForward(model,device,True,False),prompt,n,es,snap.clone,truth,w,f,mode,
                        cp,sync=sync,allowed_widths=allowed,round_verifier=verifier.round)
                args=copy.copy(a);args.source="latent" if name=="v271_latent" else "combined"
                active=runtime if name!="v271_local" else None
                return decode(model,torch.tensor([prompt],device=device),n,es,drafter,net if active else None,active,
                    vocab if active else [],prior,args,full_table if name.endswith("_full") else table,snap,cp,
                    round_verifier=verifier.round)
            warm=encode("A workshop notebook records simple measurements.",suite!="legacy")[0].tolist()
            warm_truth,_=greedy(raw,warm,16,es,sync)
            for name in names:
                try:run(name,warm,16,warm_truth if name in specs else None)
                except Exception as exc:
                    if name=="baseline" or "out of memory" in str(exc).lower():raise
                    print(f"Warmup {name}: {type(exc).__name__}: {exc}",flush=True)
            for i,(category,q,answer) in enumerate(tasks):
                prompt=encode(q,suite!="legacy",suite=="fast")[0].tolist()
                truth,_=greedy(raw,prompt,tokens,es,sync)
                for rep in range(repeats):
                    row=dict(question=q,category=category,confirmation_topic=category if suite=="confirmation" else q,
                        repeat=rep,reference_ids=truth,baseline_correct=correct(tok.decode(truth,skip_special_tokens=True),answer) if answer is not None else None)
                    order=names[(i+rep)%len(names):]+names[:(i+rep)%len(names)]
                    for name in order:
                        try:
                            verifier.disabled.clear()
                            before=verifier.routes.copy()
                            y,m=run(name,prompt,tokens,truth if name in specs else None)
                            m["routes"]=dict(verifier.routes-before)
                            mismatch=first_mismatch(truth,y)
                            row[name]=m;row[name+"_ids"]=y;row[name+"_exact"]=mismatch is None and m.get("exact_control",True)
                            row[name+"_mismatch"]=mismatch;row[name+"_correct"]=correct(tok.decode(y,skip_special_tokens=True),answer) if answer is not None else None
                            if not row[name+"_exact"]:print(f"NOT EXACT {suite} {i+1} {name}: {mismatch or m.get('error')}",flush=True)
                        except Exception as exc:
                            if name=="baseline" or "out of memory" in str(exc).lower():raise
                            row[name]=dict(seconds=None,error=f"{type(exc).__name__}: {str(exc)[:240]}");row[name+"_exact"]=False
                    rows.append(row);summary=summarize(rows,names,expected,suite)
                    atomic_json(a.output_dir/(suite+".json"),dict(config=cfg,environment=env,suite=suite,expected=expected,rows=rows,summary=summary))
                    print(f"{suite} {len(rows)}/{expected} ETA={(time.monotonic()-started)*(expected-len(rows))/len(rows):.0f}s "+
                        " ".join(f"{n}={summary[n].get('speedup',0):.3f}x exact={summary[n]['all_exact']}" for n in names),flush=True)
            return all(summary[n]["all_exact"] for n in names)
        ok=True
        if a.stage!="confirm":
            specs={}
            for mode,widths in (("full",verifier.selected),("checkpoint",cp.widths)):
                for w in sorted(set(widths)&{2,4,8,9,16,17,18,20,24,32,64,128}):
                    for f in (.5,1.):
                        specs[f"oracle_{mode}_w{w}_p{f:g}"]=(mode,w,f)
            ok=evaluate("oracle",oracle_cases()[:1 if a.stage=="smoke" else 3],
                32 if a.stage=="smoke" else a.oracle_tokens,1 if a.stage=="smoke" else 2,specs) and ok
        if a.stage!="diagnostic":
            smoke=a.stage=="smoke"
            if a.stage!="confirm":
                ok=evaluate("legacy",[("legacy",q,None) for q in PROMPTS][:1 if smoke else 6],
                            32 if smoke else a.legacy_tokens,1) and ok
                ok=evaluate("pilot",evaluation_cases("pilot")[:2 if smoke else 16],32 if smoke else 128,1) and ok
            ok=evaluate("fast",cases()[:2 if smoke else 50],32 if smoke else 64,1) and ok
            if a.stage=="confirm":
                ok=evaluate("confirmation",evaluation_cases("confirmation"),a.confirmation_tokens,a.confirmation_repeats) and ok
        atomic_json(a.output_dir/"finished.json",dict(all_exact=ok,stage=a.stage,routes=dict(verifier.routes),disabled=[list(x) for x in sorted(verifier.disabled)]))
        if not ok:raise SystemExit(2)

if __name__=="__main__":main()
