"""Final V27 research runner: train, profile, oracle or matched evaluation."""
import argparse
import collections
import hashlib
import json
import math
import time
from pathlib import Path
from experiments.qwen.qwen_v27_train import train,load,evaluation_cases
from experiments.qwen.qwen_v27_verify import Router,profile,choose,verify_round
from experiments.qwen.qwen_v26_scale_oracle import oracle_cases,injected_block,lookup
from experiments.qwen.qwen_v26_scale_cuda import greedy
from experiments.qwen.qwen_v24_decode import TargetForward
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.run_qwen_v24 import paired_interval

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3.5-2B");p.add_argument("--model-revision")
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--dtype",choices=["bfloat16","float32"],default="bfloat16")
    p.add_argument("--experiment",choices=["train","profile","oracle","eval"],default="eval")
    p.add_argument("--suite",choices=["pilot","confirmation","fast","ceiling"],default="pilot")
    p.add_argument("--horizon",type=int,choices=[16,32],default=32)
    p.add_argument("--caps",nargs="+",type=int)
    p.add_argument("--seed",type=int,default=2701);p.add_argument("--teacher-tokens",type=int,default=65536)
    p.add_argument("--teacher-max-new",type=int,default=256);p.add_argument("--teacher-stride",type=int,default=2)
    p.add_argument("--teacher-topk",type=int,default=32);p.add_argument("--shortlist",type=int,default=8192)
    p.add_argument("--dim",type=int,default=256);p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=16);p.add_argument("--train-steps",type=int,default=2500)
    p.add_argument("--finetune-steps",type=int,default=1000);p.add_argument("--calibration-steps",type=int,default=400)
    p.add_argument("--min-validation-examples",type=int,default=2000);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--temperature",type=float,default=2.);p.add_argument("--kd-weight",type=float,default=.5)
    p.add_argument("--hidden-weight",type=float,default=.5);p.add_argument("--free-weight",type=float,default=.7)
    p.add_argument("--prefix-decay",type=float,default=.95);p.add_argument("--survival-weight",type=float,default=.5)
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512])
    p.add_argument("--profile-repeats",type=int,default=1);p.add_argument("--calibration-prompts",type=int,default=3)
    p.add_argument("--calibration-offset",type=int,default=12);p.add_argument("--margin-factor",type=float,default=2.)
    p.add_argument("--verify-backend",choices=["auto","original"],default="auto")
    p.add_argument("--proposal-backend",choices=["auto","eager","fused"],default="auto")
    p.add_argument("--proposal-repeats",type=int,default=8);p.add_argument("--query-interval",type=int,default=4)
    p.add_argument("--min-gain",type=float,default=1.05);p.add_argument("--strict",action="store_true")
    p.add_argument("--strict-control",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--hf-baselines",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--tokens",type=int,default=128);p.add_argument("--limit",type=int,default=16)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--oracle-widths",nargs="+",type=int)
    p.add_argument("--fractions",nargs="+",type=float,default=[0.,.25,.5,.75,1.])
    p.add_argument("--corpus-file");p.add_argument("--checkpoint",default="logs/v27-latent.pt")
    p.add_argument("--output",default="logs/v27.json")
    return p

def check_args(p,a):
    if a.caps is None:a.caps=[16,32] if a.horizon==32 else [16]
    if a.oracle_widths is None:a.oracle_widths=[4,8,16,32] if a.horizon==32 else [4,8,16]
    if (min(a.caps)<1 or max(a.caps)>a.horizon or len(set(a.caps))!=len(a.caps)
        or min(a.oracle_widths)<2 or max(a.oracle_widths)>a.horizon+1
        or not all(0<=f<=1 for f in a.fractions) or not 1<=a.calibration_prompts<=4
        or min(a.profile_contexts)<4 or min(a.profile_repeats,a.proposal_repeats,a.query_interval,
        a.tokens,a.limit,a.repeats,a.train_steps,a.finetune_steps,a.calibration_steps,a.batch_size,
        a.teacher_stride,a.shortlist,a.teacher_topk,a.min_validation_examples)<1
        or a.teacher_max_new<=a.horizon or a.teacher_tokens<1 or a.calibration_offset<0
        or not all(math.isfinite(x) for x in (a.lr,a.temperature,a.kd_weight,a.hidden_weight,a.free_weight,a.prefix_decay,a.survival_weight,a.margin_factor,a.min_gain))
        or a.lr<=0 or a.temperature<=0 or not 0<=a.kd_weight<=1 or not 0<=a.free_weight<=1
        or not 0<a.prefix_decay<=1 or min(a.survival_weight,a.hidden_weight)<0 or a.margin_factor<1 or a.min_gain<1):
        p.error("invalid V27 options")
    if a.experiment=="oracle" and a.suite!="ceiling":p.error("oracle requires ceiling suite")
    if a.experiment=="eval" and a.suite=="ceiling":p.error("ceiling is oracle-only")
    if a.experiment=="eval" and not Path(a.checkpoint).is_file():p.error("checkpoint missing")

def decode(router,prompt,limit,eos,a,runtime=None,net=None,vocab=None,cap=32,truth=None,fraction=1.,lookup_only=False):
    """Real decode is blind to reference IDs. Only the oracle receives truth."""
    import torch
    sync=lambda:torch.cuda.synchronize(router.device)
    sync();start=time.perf_counter();before=router.routes.copy();cache,p,hidden=router.original(prompt,None)
    nxt=p[-1];out=[];history=list(prompt);m=collections.Counter();phase=collections.Counter()
    m["target_calls"]=1;phase["prefill"]=time.perf_counter()-start
    token_map={t:i for i,t in enumerate(vocab or [])};next_query=0;ok=True;reason=None
    greedy_cost=router.greedy_cost
    while len(out)<limit:
        pos=len(out)
        if truth is not None and (pos>=len(truth) or nxt!=truth[pos]):
            ok=False;reason=f"anchor mismatch at {pos}";break
        if nxt in eos or pos+1==limit:out.append(nxt);break
        remaining=min(cap,limit-pos-1)
        tokens=[];expected=None
        if truth is not None:
            w=min(remaining+1,len(truth)-pos)
            # Oracle diagnostic uses requested width even if unsupported,
            # with sequential fallback explicitly counted, not a fake speedup.
            if w>=2:
                block,expected=injected_block(truth,pos,w,fraction);tokens=block[1:]
        elif lookup_only:
            t=time.perf_counter();tokens=lookup(history+[nxt],remaining,4);phase["proposal"]+=time.perf_counter()-t
            widths=[w for w in router.selected if w<=len(tokens)+1]
            tokens=tokens[:max(widths,default=1)-1]
        elif runtime is not None and pos>=next_query:
            t=time.perf_counter();anchor=torch.tensor([token_map.get(nxt,net.oov)],device=router.device)
            prob=net.gate_survival(hidden,anchor)[0].tolist()
            gate=time.perf_counter()-t;phase["gate"]+=gate;m["queries"]+=1
            if router.strict:
                available=runtime.available(remaining);decision=dict(horizon=max(available)) if available else None
            else:
                costs={k:runtime.cost(k) for k in runtime.available(remaining)}
                decision=choose(router,prob,costs,greedy_cost,gate,a.min_gain,remaining)
            if decision:
                t=time.perf_counter();guess,survival=runtime.propose(hidden,anchor,decision["horizon"])
                elapsed=time.perf_counter()-t;phase["proposal"]+=elapsed
                for item in guess:
                    if item>=len(vocab):break
                    tokens.append(vocab[item])
                    if tokens[-1] in eos:break
                if not router.strict:
                    # Re-evaluate the actually generated prefix using the
                    # conservative intersection of gate and post-rollout hazard.
                    p=[min(u,v) for u,v in zip(prob,survival)]
                    costs={k:max(elapsed,runtime.cost(decision["horizon"])) for k in range(1,len(tokens)+1)}
                    decision=choose(router,p,costs,greedy_cost,gate,a.min_gain,len(tokens))
                    tokens=tokens[:decision["horizon"]] if decision else []
                m["draft_queries"]+=1
            if not tokens:m["bypasses"]+=1;next_query=pos+a.query_interval
        if tokens:
            # EOS cannot be followed by extra candidates in real decoding.
            for j,tok in enumerate(tokens):
                if tok in eos:tokens=tokens[:j+1];break
            block=[nxt]+tokens
            cache,good,nxt,hidden,b=verify_round(router,cache,block);committed=block[:good]
            m["rounds"]+=1;m["proposed"]+=len(tokens);m["accepted"]+=good-1
            m["target_calls"]+=b["calls"]
            for k in ("replay_tokens","guard_fallbacks","sequential_rounds","guarded_rounds","guarded_accepted"):m[k]+=b[k]
            m["backend_failures"]+=b.get("backend_failures",0)
            for k in ("snapshot_seconds","verification_seconds","replay_seconds"):phase[k]+=b[k]
            if expected is not None and (good-1!=expected or committed!=truth[pos:pos+good]):
                ok=False;reason=f"controlled rejection mismatch at {pos}: expected {expected}, accepted {good-1}"
                out.extend(committed);break
        else:
            t=time.perf_counter();cache,p,hidden=router.single(nxt,cache)
            elapsed=time.perf_counter()-t;phase["greedy"]+=elapsed
            greedy_cost=.9*greedy_cost+.1*elapsed;committed=[nxt];nxt=p[-1];m["target_calls"]+=1
        out.extend(committed);history.extend(committed)
        if out[-1] in eos:break
    sync();return out,dict(seconds=time.perf_counter()-start,tokens=len(out),
        **{k:m[k] for k in ("target_calls","rounds","proposed","accepted","queries","draft_queries","bypasses",
        "replay_tokens","guard_fallbacks","sequential_rounds","guarded_rounds","guarded_accepted","backend_failures")},
        phase_seconds=dict(phase),replay_routes=dict(router.routes-before),exact_control=ok,error=reason)

def summarize(rows,names,expected,strict=False):
    summary={}
    for name in names:
        group=[r for r in rows if r.get(name,{}).get("seconds") is not None]
        if not group:
            summary[name]=dict(completed=0,expected=expected,all_exact=False);continue
        seconds=sum(r[name]["seconds"] for r in group);tokens=sum(r[name]["tokens"] for r in group)
        baseline=sum(r["baseline"]["seconds"] for r in group)
        exact=len(group)==expected and all(r.get(name+"_exact") and r.get("baseline_exact") for r in group)
        ci=paired_interval(group,name) if exact else None
        accepted=sum(r[name].get("accepted") or 0 for r in group)
        proposed=sum(r[name].get("proposed") or 0 for r in group)
        rounds=sum(r[name].get("rounds") or 0 for r in group)
        accuracy=[r for r in group if r.get("baseline_correct") is not None]
        regressions=sum(bool(r["baseline_correct"] and not r.get(name+"_correct")) for r in accuracy)
        hf=paired_interval(group,name,"hf_greedy") if exact and name!="hf_greedy" and all(r.get("hf_greedy_exact") for r in group) else None
        # A measured exact faster HF greedy path is a required comparator.
        eligible=bool(exact and not strict and name.startswith("v27_") and name!="v27_strict"
            and accepted>0 and not regressions and ci and ci["low"]>1 and hf and hf["low"]>1
            and sum(r[name].get("guarded_accepted",0) for r in group)>0
            and not any(r[name].get("backend_failures",0) for r in group))
        phase=collections.Counter();routes=collections.Counter()
        for r in group:phase.update(r[name].get("phase_seconds",{}));routes.update(r[name].get("replay_routes",{}))
        summary[name]=dict(phase_seconds=dict(phase),routes=dict(routes),completed=len(group),expected=expected,all_exact=exact,tps=tokens/max(seconds,1e-12),
            seconds=seconds,speedup=baseline/max(seconds,1e-12),interval=ci,hf_interval=hf,
            accepted=accepted if all(r[name].get("accepted") is not None for r in group) else None,
            proposed=proposed if all(r[name].get("proposed") is not None for r in group) else None,
            acceptance=accepted/max(1,proposed) if all(r[name].get("accepted") is not None for r in group) else None,
            accepted_per_round=accepted/max(1,rounds) if all(r[name].get("rounds") is not None for r in group) else None,
            rounds=rounds,guarded_rounds=sum(r[name].get("guarded_rounds",0) for r in group),
            guard_fallbacks=sum(r[name].get("guard_fallbacks",0) for r in group),
            backend_failures=sum(r[name].get("backend_failures",0) for r in group),
            guarded_accepted=sum(r[name].get("guarded_accepted",0) for r in group),
            replay_tokens=sum(r[name].get("replay_tokens",0) for r in group),
            target_calls=sum(r[name].get("target_calls") or 0 for r in group) if all(r[name].get("target_calls") is not None for r in group) else None,
            regressions=regressions,accuracy=sum(bool(r.get(name+"_correct")) for r in accuracy)/len(accuracy) if accuracy else None,
            baseline_accuracy=sum(bool(r["baseline_correct"]) for r in accuracy)/len(accuracy) if accuracy else None,
            eligible_for_speedup_claim=eligible,diagnostics_only=name.startswith("oracle_") or name=="v27_strict")
    return summary

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def main():
    p=parser();a=p.parse_args();check_args(p,a)
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.qwen.run_qwen_v20 import make_snapshotter
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v19 import first_mismatch
    from experiments.qwen.qwen_v26_inference import Runtime
    device=torch.device("cuda",a.gpu);torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.model_revision)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.model_revision,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id;eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:eos.add(tok.eos_token_id)
    def encode(q,chat=True,fast=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([dict(role="user",content=q+(" Answer with only the answer, no explanation." if fast else ""))],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return tok(q,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        return tok(q,return_tensors="pt").input_ids.to(device)
    if a.experiment=="train":train(model,tok,device,eos,a,encode);return
    snap=make_snapshotter(model,encode("Cached sequential timing check."),"auto")
    profile_path=Path(a.output).with_suffix(".profile.json")
    report,dispatch=profile(model,tok,device,snap,a,encode,lambda d:atomic_json(profile_path,d))
    atomic_json(profile_path,report)
    if a.experiment=="profile":atomic_json(a.output,report);return
    router=Router(model,device,snap,report,dispatch,a.margin_factor,a.strict)
    strict_router=Router(model,device,snap,report,dispatch,a.margin_factor,True)
    print("V27 admitted widths:",sorted(router.selected),flush=True)
    if not router.selected:
        print("WARNING: no admitted batched width; verification will use sequential fallback.",flush=True)
    payload=net=runtime=None
    if a.experiment=="eval":
        payload,net=load(model,device,a)
        # Profile fixed drafter horizons only where the hardware can use them.
        widths=sorted(set(router.selected)&{2,3,4,5,6,7,8,9,12,16,17,24,32,33})
        runtime=Runtime(net,dict(h=payload["probe_h"],a=payload["probe_a"]),device,widths,
            enable=a.proposal_backend!="eager",allow_graph=a.proposal_backend=="auto",repeats=a.proposal_repeats)
    config=vars(a);env=dict(model=a.model,dtype=a.dtype,requested_revision=a.model_revision,
        model_revision=getattr(model.config,"_commit_hash",None),gpu=torch.cuda.get_device_name(device),
        torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,
        parameters=sum(x.numel() for x in model.parameters()),approved_widths=sorted(router.selected),
        checkpoint_sha256=digest(a.checkpoint) if payload else None,training_config=payload["training_config"] if payload else None,
        corpus=payload["corpus"] if payload else None,training_metrics=payload["metrics"] if payload else None,
        proposal_runtime=runtime.report() if runtime else None)
    if a.experiment=="oracle":
        tasks=oracle_cases()[:a.limit];specs={f"oracle_w{w}_p{f:g}":(w,f) for w in a.oracle_widths for f in a.fractions}
        names=["baseline",*specs]
    else:
        tasks=(cases() if a.suite=="fast" else evaluation_cases(a.suite))[:a.limit]
        specs={};names=["baseline",*[f"v27_{k}" for k in a.caps]]
        if a.suite!="fast":
            names+=["prompt_lookup"]
            if a.strict_control:names+=["v27_strict"]
        if a.hf_baselines:
            names+=["hf_greedy"]
            if a.suite!="fast":names+=["hf_prompt_lookup","hf_mtp"]
    sync=lambda:torch.cuda.synchronize(device);raw=TargetForward(model,device,False,False)
    def run(name,prompt,n,truth=None):
        if name=="baseline":return greedy(raw,prompt,n,eos,sync)
        if name.startswith("hf_"):
            ids=torch.tensor([prompt],device=device);sync();t=time.perf_counter()
            options={}
            if name=="hf_prompt_lookup":options.update(prompt_lookup_num_tokens=max(a.caps),max_matching_ngram_size=4)
            if name=="hf_mtp":options["use_mtp"]=True
            out=model.generate(input_ids=ids,do_sample=False,num_beams=1,use_cache=True,max_new_tokens=n,
                eos_token_id=sorted(eos) or None,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else min(eos,default=0),**options)
            sync();y=out[0,len(prompt):].tolist()
            return y,dict(seconds=time.perf_counter()-t,tokens=len(y),accepted=None,proposed=None,rounds=None,target_calls=None)
        if name in specs:
            w,f=specs[name];return decode(router,prompt,n,eos,a,cap=w-1,truth=truth,fraction=f)
        if name=="prompt_lookup":return decode(router,prompt,n,eos,a,cap=max(a.caps),lookup_only=True)
        return decode(strict_router if name=="v27_strict" else router,prompt,n,eos,a,runtime,net,payload["vocab"],
                      cap=max(a.caps) if name=="v27_strict" else int(name.split("_")[1]))
    rows=[];skipped={};expected=len(tasks)*a.repeats;started=time.monotonic()
    with torch.inference_mode():
        for i,(category,q,answer) in enumerate(tasks):
            prompt=encode(q,True,a.suite=="fast")[0].tolist();truth,_=greedy(raw,prompt,a.tokens,eos,sync)
            if not rows:
                warm,_=greedy(raw,prompt,min(8,a.tokens),eos,sync)
                for name in names:
                    try:run(name,prompt,min(8,a.tokens),warm if name in specs else None)
                    except Exception as exc:
                        if name=="baseline" or name.startswith("v27_"):raise
                        skipped[name]=f"warmup {type(exc).__name__}: {str(exc)[:200]}"
            for rep in range(a.repeats):
                row=dict(question=q,category=category,confirmation_topic=category if a.suite in ("pilot","confirmation") else q,repeat=rep,
                    baseline_correct=correct(tok.decode(truth,skip_special_tokens=True),answer) if answer is not None else None)
                order=names[(i+rep)%len(names):]+names[:(i+rep)%len(names)]
                for name in order:
                    if name in skipped:row[name]=dict(seconds=None,error=skipped[name]);row[name+"_exact"]=False;continue
                    try:
                        torch.cuda.reset_peak_memory_stats(device)
                        y,m=run(name,prompt,a.tokens,truth if name in specs else None)
                        mismatch=first_mismatch(truth,y)
                        row[name]=m;row[name+"_ids"]=y;row[name+"_exact"]=mismatch is None and m.get("exact_control",True)
                        row[name+"_mismatch"]=mismatch;row[name+"_correct"]=correct(tok.decode(y,skip_special_tokens=True),answer) if answer is not None else None
                        m["peak_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
                    except Exception as exc:
                        if name=="baseline":raise
                        row[name]=dict(seconds=None,error=f"{type(exc).__name__}: {str(exc)[:240]}");row[name+"_exact"]=False
                    if not row[name+"_exact"]:print("NOT EXACT",name,i+1,row[name].get("error") or row.get(name+"_mismatch"),flush=True)
                rows.append(row);summary=summarize(rows,names,expected,a.strict)
                atomic_json(a.output,dict(config=config,environment=env,rows=rows,summary=summary,expected=expected,skipped=skipped,
                    actual_routes=dict(router.routes),strict_routes=dict(strict_router.routes)))
                print(f"{len(rows)}/{expected} ETA={(time.monotonic()-started)*(expected-len(rows))/len(rows):.0f}s",
                    " ".join(f"{n}={summary[n].get('speedup',0):.3f}x exact={summary[n]['all_exact']}" for n in names if n.startswith("v27_")),flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    essential=["baseline"]+[n for n in names if n.startswith("v27_")]
    if any(not summary[n]["all_exact"] for n in essential):raise SystemExit(2)

if __name__=="__main__":main()
