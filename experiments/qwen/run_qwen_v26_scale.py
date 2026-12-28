"""V26 scaling/ceiling experiments, real baseline comparison and exact audits.

Oracle future IDs are isolated in the diagnostic benchmark only. Real methods
never receive the reference. All timings include prefill, proposal and commit.
"""
import argparse
import contextlib
import hashlib
import json
import math
import time
from pathlib import Path
from experiments.qwen.qwen_v26_scale_cuda import greedy,calibrate
from experiments.qwen.qwen_v26_scale_oracle import benchmark,delay_projection,oracle_cases
from experiments.qwen.qwen_v24_decode import TargetForward
from experiments.qwen.qwen_v25_verify import cuda_profile,route
from experiments.qwen.qwen_v26_checkpoint import PrefixCheckpointer,PrefixCostTable,profile_checkpoints
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.qwen_v26_corpus import CONFIRM_TOPICS,CONFIRM_TEMPLATES,confirmation_cases
from experiments.qwen.run_qwen_v24 import paired_interval,run_profile


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--model-revision",help="Optional immutable target repository commit")
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--dtype",choices=["float32","bfloat16"],default="bfloat16")
    p.add_argument("--experiment",choices=["oracle","compare","accuracy"],default="oracle")
    p.add_argument("--suite",choices=["ceiling","confirmation","generation","fast"],default="ceiling")
    p.add_argument("--limit",type=int,default=5);p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--repeats",type=int,default=1);p.add_argument("--seed",type=int,default=2601)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--oracle-widths",nargs="+",type=int,default=[2,4,8,16,32])
    p.add_argument("--fractions",nargs="+",type=float,default=[0.,.25,.5,.75,1.])
    p.add_argument("--delay-ms",nargs="+",type=float,default=[0.,.25,1.,2.,5.])
    p.add_argument("--physical-delay-ms",type=float,default=0.,
                   help="Optional measured extra proposal delay at the middle oracle width and half acceptance")
    p.add_argument("--profile-widths",nargs="+",type=int,default=[2,3,4,5,8,9,16,32])
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512,2048])
    p.add_argument("--profile-repeats",type=int,default=1)
    p.add_argument("--verify-backend",choices=["auto","original","triton","native"],default="auto")
    p.add_argument("--snapshot-mode",choices=["auto","full"],default="auto")
    p.add_argument("--last-logits",action=argparse.BooleanOptionalAction,default=False,
                   help="Experimental last-logits prefill; opt in and require independent exactness")
    p.add_argument("--checkpoint-mode",choices=["auto","off"],default="auto")
    p.add_argument("--checkpoint-max-width",type=int,default=9)
    p.add_argument("--checkpoint-budget-mb",type=int,default=256)
    p.add_argument("--native-greedy",action=argparse.BooleanOptionalAction,default=False,
                   help="Experimental single-token kernel; opt in only after matched exactness checks")
    p.add_argument("--trace-cuda",action="store_true")
    p.add_argument("--checkpoint",help="Trained V26 checkpoint; required for compare/accuracy")
    p.add_argument("--source",choices=["latent","combined"],default="latent")
    p.add_argument("--proposal-backend",choices=["auto","eager","fused"],default="auto")
    p.add_argument("--proposal-profile-repeats",type=int,default=12)
    p.add_argument("--sparse-backend",choices=["auto","csr","coo"],default="auto")
    p.add_argument("--query-interval",type=int,default=8);p.add_argument("--min-gain",type=float,default=1.05)
    p.add_argument("--assistant-model",help="Optional same-tokenizer smaller target for HF assisted decoding")
    p.add_argument("--hf-baselines",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--lookup-width",type=int,default=8);p.add_argument("--lookup-ngram",type=int,default=4)
    p.add_argument("--output",default="logs/v26-scale.json")
    p.set_defaults(explore_neural=0,explore_retrieval=0,sync_phases=False)
    return p


def check_args(p,a):
    if (min(a.limit,a.tokens,a.repeats,a.profile_repeats,a.query_interval,a.proposal_profile_repeats)<1
        or a.width<2 or a.width>256 or a.seed<0 or a.gpu<0 or a.min_gain<1
        or not math.isfinite(a.min_gain) or a.checkpoint_budget_mb<1 or a.checkpoint_max_width<2
        or a.lookup_width<2 or a.lookup_ngram<1
        or not all(2<=w<=a.width for w in a.profile_widths+a.oracle_widths)
        or not set(a.oracle_widths)<=set(a.profile_widths)
        or not all(c>=4 for c in a.profile_contexts)
        or not all(math.isfinite(x) and 0<=x<=1 for x in a.fractions)
        or not all(math.isfinite(x) and x>=0 for x in a.delay_ms+[a.physical_delay_ms])):
        p.error("invalid scaling options; oracle widths must be included in profile widths")
    if a.experiment=="oracle" and a.suite!="ceiling":p.error("oracle requires disjoint --suite ceiling")
    if a.experiment!="oracle" and a.suite=="ceiling":p.error("ceiling prompts are diagnostic only")
    if a.experiment=="oracle" and a.checkpoint:p.error("oracle does not use a trained checkpoint")
    if a.experiment!="oracle" and not a.checkpoint:p.error("compare/accuracy require --checkpoint")
    if a.experiment=="accuracy" and a.suite!="fast":p.error("accuracy requires --suite fast")
    if a.assistant_model==a.model:p.error("assistant must not be the same target")


def oracle_specs(widths,fractions,full,checkpoint,physical_delay=0.):
    """Fixed widths/fractions; unavailable checkpoint widths omitted explicitly."""
    specs={}
    for mode,supported in (("full",full),("checkpoint",checkpoint)):
        for w in sorted(set(widths)&set(supported)):
            for f in sorted(set(fractions)|{1.}):
                tag=f"oracle_{mode}_w{w}_p{f:g}"
                specs[tag]=(mode,w,f,0.)
    if physical_delay>0 and full:
        ws=sorted(set(widths)&set(full))
        if ws:
            w=ws[len(ws)//2]
            specs[f"oracle_full_w{w}_p0.5_delay{physical_delay:g}ms"]=("full",w,.5,physical_delay)
    return specs


def summarize(rows,methods,expected,delays):
    out={}
    for name in methods:
        group=[r for r in rows if name in r and r[name].get("seconds") is not None]
        if not group:
            out[name]=dict(completed=0,expected=expected,all_exact=False,error=next(
                (r[name].get("error") for r in rows if name in r),None));continue
        seconds=sum(r[name]["seconds"] for r in group)
        base=sum(r["optimized_greedy"]["seconds"] for r in group)
        ordinary=sum(r["baseline"]["seconds"] for r in group)
        tokens=sum(r[name]["tokens"] for r in group)
        exact=all(r.get(name+"_exact",False) for r in group) and len(group)==len(rows)
        proposed=sum(r[name].get("proposed",0) or 0 for r in group)
        accepted=sum(r[name].get("accepted",0) or 0 for r in group)
        rounds=sum(r[name].get("rounds",0) or 0 for r in group)
        counts_known=all(r[name].get("proposed") is not None and r[name].get("accepted") is not None for r in group)
        rounds_known=all(r[name].get("rounds") is not None for r in group)
        valid=exact and len(group)==expected and all(r.get("baseline_exact",False) and r.get("optimized_greedy_exact",False) for r in group)
        oracle=name.startswith("oracle_")
        accuracy_rows=[r for r in group if r.get("baseline_correct") is not None]
        regressions=sum(bool(r["baseline_correct"] and not r.get(name+"_correct")) for r in accuracy_rows)
        ci=paired_interval(group,name,"optimized_greedy") if valid else None
        info=dict(completed=len(group),expected=expected,all_exact=exact,seconds=seconds,tps=tokens/max(seconds,1e-12),
            speedup_vs_original=ordinary/max(seconds,1e-12),speedup_vs_optimized_greedy=base/max(seconds,1e-12),
            paired_95pct_interval_vs_optimized_greedy=ci,proposed=proposed if counts_known else None,accepted=accepted if counts_known else None,
            acceptance=accepted/max(1,proposed) if counts_known else None,
            accepted_per_round=accepted/max(1,rounds) if counts_known and rounds_known else None,rounds=rounds if rounds_known else None,
            regressions=regressions,accuracy=sum(bool(r.get(name+"_correct")) for r in accuracy_rows)/len(accuracy_rows) if accuracy_rows else None,
            baseline_accuracy=sum(bool(r["baseline_correct"]) for r in accuracy_rows)/len(accuracy_rows) if accuracy_rows else None,
            diagnostics_only=oracle,matched_controls_exact=bool(valid),eligible_for_speedup_claim=bool(valid and not oracle and not regressions and ci and ci["low"]>1
                and name not in ("baseline","optimized_greedy","hf_greedy") and (name.startswith("hf_") or accepted>0)),
            replay_tokens=sum(r[name].get("replay_tokens",0) or 0 for r in group),
            replay_tokens_avoided=sum(r[name].get("replay_tokens_avoided",0) or 0 for r in group),
            checkpoint_commits=sum(r[name].get("checkpoint_commits",0) or 0 for r in group),
            target_calls=sum(r[name].get("target_calls",0) or 0 for r in group) if all(r[name].get("target_calls") is not None for r in group) else None)
        if oracle:
            physical=group[0][name].get("delay_ms",0.)
            info["controlled_fraction"]=group[0][name]["controlled_fraction"]
            info["width"]=group[0][name]["width"];info["mode"]=group[0][name]["mode"]
            info["physical_delay_ms"]=physical
            if not physical:
                info["projected_delay_sensitivity"]= [dict(**d,speedup_vs_optimized_greedy=base/max(d["seconds"],1e-12))
                    for d in delay_projection(seconds,rounds,delays)]
        out[name]=info
    primary=out.get("v26_adaptive")
    if primary and primary.get("matched_controls_exact") and primary.get("completed")==expected:
        primary["paired_comparators"]={}
        for name,other in out.items():
            if name in ("v26_adaptive","baseline","optimized_greedy") or name.startswith("oracle_"):continue
            if other.get("all_exact") and other.get("completed")==expected:
                primary["paired_comparators"][name]=dict(speedup=other["seconds"]/primary["seconds"],
                    interval=paired_interval(rows,"v26_adaptive",name))
    return out


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def main():
    p=parser();a=p.parse_args();check_args(p,a)
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from experiments.qwen.run_qwen_v20 import make_snapshotter
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v17 import suite as standard_suite
    from experiments.qwen.run_qwen_v19 import first_mismatch
    from experiments.qwen.qwen_v26_train import load
    from experiments.qwen.qwen_v26_inference import Runtime
    from experiments.qwen.qwen_v26_decode import decode
    from experiments.qwen.run_qwen_v15 import Drafter
    device=torch.device("cuda",a.gpu);torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    def load_target(name):
        return AutoModelForCausalLM.from_pretrained(name,revision=a.model_revision if name==a.model else None,dtype=getattr(torch,a.dtype)).to(device).eval()
    print(f"V26 scale target={a.model} dtype={a.dtype} experiment={a.experiment}",flush=True)
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.model_revision);model=load_target(a.model)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]) if eos is not None else set()
    if tok.eos_token_id is not None:eos.add(tok.eos_token_id)
    def encode(q,fast=False):
        if tok.chat_template:
            q=tok.apply_chat_template([dict(role="user",content=q+(" Answer with only the answer, no explanation." if fast else ""))],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return tok(q,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        return tok(q,return_tensors="pt").input_ids.to(device)
    sync=lambda:torch.cuda.synchronize(device)
    snap=make_snapshotter(model,encode("Cached sequential timing check."),a.snapshot_mode)
    cuda,dispatch=cuda_profile(model,tok,device,snap,a)
    original=run_profile(model,tok,device,snap,a);report=original
    if dispatch:
        with route(dispatch):candidate=run_profile(model,tok,device,snap,a)
        if set(map(tuple,candidate["disabled"]))-set(map(tuple,original["disabled"])):
            dispatch=None;cuda.update(selected_backend="original",selected_widths=[],transactional_rejection=True)
        else:report=candidate
    cp=PrefixCheckpointer(model,device,snap,a.checkpoint_budget_mb)
    ck=profile_checkpoints(model,tok,device,snap,a,cp,TargetForward(model,device,True,a.last_logits))
    report=dict(report,rounds=report["rounds"]+ck)
    cp_report=dict(widths=sorted(cp.widths),reason=cp.reason,rows=ck)
    raw=TargetForward(model,device,False,False);forward=TargetForward(model,device,False,a.last_logits)
    native,native_report=calibrate(model,tok,device,a.profile_contexts,a.profile_repeats,a.last_logits,a.native_greedy)
    print("Native greedy:",native_report["selected"],native_report["reason"],flush=True)
    print(f"Execution policy: last_logits={a.last_logits} native_greedy={a.native_greedy} verify_backend={a.verify_backend} checkpoint_mode={a.checkpoint_mode}",flush=True)
    def native_context():return native.enabled() if native else contextlib.nullcontext()
    full={w for w in a.profile_widths if all(r["exact"] for r in report["rounds"] if r["width"]==w and r["mode"]=="full")
          and any(r["width"]==w and r["mode"]=="full" for r in report["rounds"])}
    atomic_json(Path(a.output).with_suffix(".profile.json"),dict(cuda=cuda,checkpoint=cp_report,greedy=native_report,
        selected=report,original=original,full_widths=sorted(full)))
    skipped={};specs=oracle_specs(a.oracle_widths,a.fractions,full,cp.widths,a.physical_delay_ms) if a.experiment=="oracle" else {}
    if a.experiment=="oracle" and not specs:raise RuntimeError("no preflight-passing oracle width")
    methods=["baseline","optimized_greedy",*specs]
    if a.experiment=="compare":
        methods.append("prompt_lookup")
        if not full:skipped["prompt_lookup"]="no approved full-verification widths";methods.remove("prompt_lookup")
        if a.hf_baselines:methods+=["hf_greedy","hf_prompt_lookup","hf_mtp"]
    payload=net=runtime=retrieval=table=None
    if a.checkpoint:
        payload,nets=load(model,device,a);net=nets["prefix"]
        del nets
        probe=dict(h=payload["proposal_probe_h"],a=payload["proposal_probe_a"])
        runtime=Runtime(net,probe,device,a.profile_widths,enable=a.proposal_backend!="eager",
                        allow_graph=a.proposal_backend=="auto",repeats=a.proposal_profile_repeats)
        retrieval=Drafter()
        if a.source=="combined":
            for prompt,generated in payload["train_sequences"]:retrieval.observe(prompt+generated)
        table=PrefixCostTable(report)
        methods.append("v26_adaptive")
    assistant=None
    if a.experiment=="compare" and a.hf_baselines and a.assistant_model:
        try:
            assistant_tok=AutoTokenizer.from_pretrained(a.assistant_model)
            if assistant_tok.get_vocab()!=tok.get_vocab() or assistant_tok.eos_token_id!=tok.eos_token_id:
                raise ValueError("assistant tokenizer vocabulary/EOS differs")
            assistant=load_target(a.assistant_model)
            assistant.generation_config.num_assistant_tokens=a.lookup_width-1
            assistant.generation_config.num_assistant_tokens_schedule="constant"
            assistant.generation_config.assistant_confidence_threshold=0.
            methods.append("hf_assisted")
        except Exception as exc:
            assistant=None;torch.cuda.empty_cache();skipped["hf_assisted"]=f"{type(exc).__name__}: {str(exc)[:240]}"
    elif a.experiment=="compare" and a.hf_baselines:skipped["hf_assisted"]="no smaller assistant configured"
    # HF baselines may reject hybrid cache cropping. No replacement, no claimed
    # measurement. A custom prompt lookup comparator remains available.
    def hf_run(name,ids,n):
        kw=dict(input_ids=ids,do_sample=False,num_beams=1,max_new_tokens=n,use_cache=True,
                eos_token_id=sorted(eos) or None,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else min(eos,default=0))
        if name=="hf_prompt_lookup":kw.update(prompt_lookup_num_tokens=a.lookup_width-1,max_matching_ngram_size=a.lookup_ngram)
        elif name=="hf_assisted":kw["assistant_model"]=assistant
        elif name=="hf_mtp":kw["use_mtp"]=True
        sync();t=time.perf_counter();result=model.generate(**kw);sync()
        return result[0,ids.shape[1]:].tolist(),dict(seconds=time.perf_counter()-t,tokens=result.shape[1]-ids.shape[1],
            target_calls=None,accepted=None,proposed=None,rounds=None)
    def run(name,ids,prompt,n,truth=None):
        if name=="baseline":return greedy(raw,prompt,n,eos,sync)
        if name=="optimized_greedy":
            before=native.hits if native else 0
            with native_context():y,m=greedy(forward,prompt,n,eos,sync)
            m["native_kernel_calls"]=native.hits-before if native else 0
            return y,m
        if name.startswith("hf_"):return hf_run(name,ids,n)
        if name=="v26_adaptive":
            active=PrefixCostTable(dict(report,rounds=[r for r in report["rounds"] if r["mode"]!="checkpoint" or r["width"] in cp.widths]))
            with native_context(),route(dispatch):
                y,m=decode(model,ids,n,eos,retrieval,net,runtime,payload["vocab"],payload["retrieval"],a,active,snap,cp)
            direct=m["sources"]["direct"]
            m.update(accepted=direct["accepted"],proposed=direct["proposed"],rounds=direct["blocks"],
                checkpoint_commits=sum(s.get("checkpoint_commits",0) for s in m["sources"].values()),
                replay_tokens=sum(s.get("replay_tokens",0) for s in m["sources"].values()),
                replay_tokens_avoided=sum(s.get("replay_tokens_avoided",0) for s in m["sources"].values()))
            return y,m
        if name=="prompt_lookup":
            with native_context(),route(dispatch):
                return benchmark(forward,prompt,n,eos,snap.clone,width=a.lookup_width,lookup_ngram=a.lookup_ngram,
                    sync=sync,allowed_widths=full)
        mode,w,f,delay=specs[name]
        with native_context(),route(dispatch):
            return benchmark(forward,prompt,n,eos,snap.clone,truth=truth,width=w,fraction=f,mode=mode,
                checkpointer=cp if mode=="checkpoint" else None,sync=sync,delay_ms=delay,
                allowed_widths=cp.widths if mode=="checkpoint" else full)
    tasks=(oracle_cases() if a.suite=="ceiling" else cases() if a.suite=="fast" else confirmation_cases() if a.suite=="confirmation" else standard_suite(a.suite))[:a.limit]
    if not tasks:raise ValueError("empty suite")
    environment=dict(target=a.model,requested_revision=a.model_revision,model_revision=getattr(model.config,"_commit_hash",None),dtype=a.dtype,
        parameters=sum(x.numel() for x in model.parameters()),
        assistant=dict(model=a.assistant_model,revision=getattr(assistant.config,"_commit_hash",None),
            parameters=sum(x.numel() for x in assistant.parameters())) if assistant is not None else None,gpu=torch.cuda.get_device_name(device),
        torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,
        native_greedy=native_report,execution_policy=dict(native_greedy=a.native_greedy,last_logits=a.last_logits,verify_backend=a.verify_backend,checkpoint_mode=a.checkpoint_mode),verification_backend=cuda["selected_backend"],checkpoint_widths=sorted(cp.widths),
        full_widths=sorted(full),unavailable_oracle_widths={"full":sorted(set(a.oracle_widths)-full),
        "checkpoint":sorted(set(a.oracle_widths)-cp.widths)},checkpoint_sha256=digest(a.checkpoint) if a.checkpoint else None,
        training_seed=payload["training_config"]["seed"] if payload else None,
        training_config=payload["training_config"] if payload else None,corpus=payload["corpus"] if payload else None,
        proposal_runtime=runtime.report() if runtime else None,
        oracle_prompt_sha256=hashlib.sha256(json.dumps(oracle_cases()).encode()).hexdigest(),
        confirmation_prompt_sha256=hashlib.sha256(json.dumps(confirmation_cases()).encode()).hexdigest(),
        notes="Peak allocated bytes include all resident models and runtime state. Oracle and injected-latency projection are diagnostics, not deployable acceleration. HF methods unsupported/mismatching are not substituted.")
    rows=[];expected=len(tasks)*a.repeats;started=time.monotonic()
    with torch.inference_mode():
        for i,(category,q,answer) in enumerate(tasks):
            ids=encode(q,a.suite=="fast");prompt=ids[0].tolist()
            # Reference is generated outside measured timing. Real methods
            # never get it. The timed baseline is independently executed.
            truth,_=greedy(raw,prompt,a.tokens,eos,sync)
            if not rows:
                warmtruth,_=greedy(raw,prompt,min(8,a.tokens),eos,sync)
                for name in methods:
                    try:
                        run(name,ids,prompt,min(8,a.tokens),warmtruth if name in specs else None)
                    except Exception as exc:
                        if name in ("baseline","optimized_greedy","v26_adaptive"):raise
                        skipped[name]=f"warmup: {type(exc).__name__}: {str(exc)[:240]}"
                        if "out of memory" in str(exc).lower():torch.cuda.empty_cache()
            for rep in range(a.repeats):
                grams=[tuple(truth[j:j+4]) for j in range(max(0,len(truth)-3))]
                row=dict(question=q,category=category,repeat=rep,
                    repeated_4gram_fraction=1-len(set(grams))/len(grams) if grams else 0.,
                    unique_token_ratio=len(set(truth))/max(1,len(truth)))
                if a.suite=="confirmation":
                    row["confirmation_topic"]=next((topic for topic in CONFIRM_TOPICS if topic in q),q)
                row["baseline_correct"]=correct(tok.decode(truth,skip_special_tokens=True),answer) if answer is not None else None
                shift=(i+rep)%len(methods);order=methods[shift:]+methods[:shift]
                row["order"]=order
                for name in order:
                    if name in skipped:
                        row[name]=dict(seconds=None,error=skipped[name]);row[name+"_exact"]=False;continue
                    try:
                        torch.cuda.reset_peak_memory_stats(device)
                        y,m=run(name,ids,prompt,a.tokens,truth if name in specs else None)
                        m["peak_allocated_bytes_all_resident_models"]=torch.cuda.max_memory_allocated(device)
                        mismatch=first_mismatch(truth,y)
                        row[name]=m;row[name+"_ids"]=y;row[name+"_exact"]=mismatch is None and m.get("exact_control",True)
                        row[name+"_mismatch"]=mismatch
                        row[name+"_correct"]=correct(tok.decode(y,skip_special_tokens=True),answer) if answer is not None else None
                    except Exception as exc:
                        if name in ("baseline","optimized_greedy"):raise
                        skipped[name]=f"{type(exc).__name__}: {str(exc)[:240]}"
                        row[name]=dict(seconds=None,error=skipped[name]);row[name+"_exact"]=False
                        if "out of memory" in str(exc).lower():torch.cuda.empty_cache()
                    if not row[name+"_exact"]:
                        print(f"V26 scale NOT EXACT/UNSUPPORTED {name} case={i+1} {(row[name].get('error') or row.get(name+'_mismatch') or "exact-control gate failed")}",flush=True)
                rows.append(row);summary=summarize(rows,methods,expected,a.delay_ms)
                atomic_json(a.output,dict(config=vars(a),environment=environment,expected=expected,skipped=skipped,
                    summary=summary,rows=rows))
                print(f"{a.model} {a.experiment} {len(rows)}/{expected} ETA={(time.monotonic()-started)*(expected-len(rows))/len(rows):.0f}s",
                      " ".join(f"{n}={summary[n].get('speedup_vs_optimized_greedy',0):.3f}x" for n in methods if n in ("optimized_greedy","v26_adaptive","oracle_full_w8_p1","prompt_lookup")),flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    # Optional oracles and external methods can be rejected without hiding the
    # rejection. The primary method/greedy controls must be complete/exact.
    essential=["baseline","optimized_greedy"]+(["v26_adaptive"] if payload else [])
    if any(not summary[n]["all_exact"] or summary[n]["completed"]!=expected for n in essential):raise SystemExit(2)

if __name__=="__main__":main()
