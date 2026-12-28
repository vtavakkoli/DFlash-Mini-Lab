"""V27.1 research validation extension: EOS, diverse tasks, wide checkpoints,
matched established-style speculative controls and improved predictor ablation.
"""
import argparse
import collections
import copy
import hashlib
import json
import math
import re
import time
from pathlib import Path
from experiments.qwen.qwen_v272_cases import cases as research_cases,case_digest,repetition
from experiments.qwen.qwen_v272_baselines import Assistant,compare,tokenizer_compatible
from experiments.qwen.qwen_v271_verify import profile,Verifier
from experiments.qwen.run_qwen_v271 import parser as base_parser,check_args,summarize,digest,TRAIN,CAL
from experiments.qwen.qwen_v24_train import atomic_json


def parser():
    p=base_parser();p.description=__doc__
    p.set_defaults(dtype="float32",checkpoint_max_width=32,checkpoint_budget_mb=1024,
                   profile_widths=[2,3,4,5,6,7,8,9,12,16,24,32,64,128],
                   confirmation_tokens=512,stage="confirm")
    p.add_argument("--longform-tokens",type=int,default=1024);p.add_argument("--longform-repeats",type=int,default=1)
    p.add_argument("--baseline-widths",nargs="+",type=int,default=[8,32])
    p.add_argument("--assistant-model");p.add_argument("--assistant-revision")
    p.add_argument("--assistant-dtype",choices=["bfloat16","float32"],default="bfloat16")
    p.add_argument("--include-oracle",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--native-hf",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--reference-checkpoint");p.add_argument("--allow-reference-dtype-transfer",action="store_true")
    p.add_argument("--neural-query-interval",type=int,default=1);p.add_argument("--neural-warmup",type=int,default=0)
    return p


def resolved_revision(model,requested):
    """Record the exact local Hub snapshot when the model config has no hash."""
    try:
        from transformers.utils.hub import cached_file
        path=cached_file(model,"config.json",revision=requested,local_files_only=True)
        if path:
            m=re.search(r"[/\\]snapshots[/\\]([a-fA-F0-9]{40})(?:[/\\]|$)",str(path))
            if m:return m[1]
    except Exception:pass
    return requested if requested and re.fullmatch(r"[a-fA-F0-9]{40}",requested) else None


def stratified(rows,names):
    """Describe the exact workload; use target reference repetition and EOS
    status, never method outputs to choose strata."""
    result={}
    for label,match in (
        ("low_repetition",lambda r:r["repetition"]["stratum"]=="low"),
        ("medium_repetition",lambda r:r["repetition"]["stratum"]=="medium"),
        ("high_repetition",lambda r:r["repetition"]["stratum"]=="high"),
        ("eos_terminated",lambda r:r["repetition"]["eos_terminated"]),
        ("length_limited",lambda r:r["repetition"]["length_limited"])):
        group=[r for r in rows if match(r)]
        if group:result[label]=dict(rows=len(group),prompts=len({r["question"] for r in group}),
            tokens=sum(len(r["reference_ids"]) for r in group),summary=summarize(group,names,len(group),"stratum"))
    return result


def compare_to_controls(rows,names,expected,primary):
    from experiments.qwen.run_qwen_v24 import paired_interval
    result={}
    for name in names:
        if name==primary:continue
        group=[r for r in rows if r.get(name+"_exact") and r.get(primary+"_exact")
               and r.get(name+"_ids")==r.get("reference_ids")==r.get(primary+"_ids")
               and r.get(name,{}).get("seconds") is not None and r.get(primary,{}).get("seconds") is not None]
        if len(group)!=expected:
            result[name]=dict(completed=len(group),expected=expected,comparable=False);continue
        speed=sum(r[name]["seconds"] for r in group)/max(1e-12,sum(r[primary]["seconds"] for r in group))
        result[name]=dict(completed=len(group),expected=expected,comparable=True,speedup=speed,interval=paired_interval(group,primary,name))
    return result


def main():
    p=parser();a=p.parse_args();check_args(p,a)
    if a.stage=="smoke":
        a.profile_widths=[2,4,8,16,32]
        a.checkpoint_max_width=32
    if (min(a.longform_tokens,a.longform_repeats,a.neural_query_interval)<1 or a.neural_warmup<0
        or not 2<=min(a.baseline_widths)<=max(a.baseline_widths)<=128
        or not 2<=a.checkpoint_max_width<=32 or a.checkpoint_budget_mb<1):p.error("invalid research options")
    if a.reference_checkpoint and not Path(a.reference_checkpoint).is_file():p.error("reference checkpoint missing")
    a.checkpoint_memory_guard=True;a.skip_final_forward=True;a.local_no_hidden=True;a.neural_gate_cooldown=4
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.qwen.run_qwen_v20 import make_snapshotter
    from experiments.qwen.run_qwen_v15 import Drafter
    from experiments.qwen.run_qwen_v16 import correct
    from experiments.qwen.qwen_v272_cases import fast_cases
    from experiments.qwen.run_qwen_v19 import first_mismatch
    from experiments.qwen.qwen_v272_train import load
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
    if not eos:raise ValueError("EOS-aware evaluation requires EOS IDs")
    sync=lambda:torch.cuda.synchronize(device)
    def encode(q,chat=True,fast=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([dict(role="user",content=q+(" Answer with only the answer, no explanation." if fast else ""))],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return tok(q,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        return tok(q,return_tensors="pt").input_ids.to(device)
    raw=TargetForward(model,device,False,False);full=TargetForward(model,device,True,False)
    with torch.inference_mode():
        snapshot=make_snapshotter(model,encode("Cached sequential timing check."),"auto")
        profile_path=a.output_dir/"verification.profile.json"
        report,dispatch,cp=profile(model,tok,device,snapshot,a,encode,lambda d:atomic_json(profile_path,d))
        atomic_json(profile_path,report)
        table=PrefixCostTable(report);full_table=PrefixCostTable(report,checkpoint=False)
        verifier=Verifier(snapshot,dispatch,report["selected"],cp)
        def predictor(path,transfer=False,reference=False):
            if not path:return None
            la=copy.copy(a);la.checkpoint=path
            if transfer or reference:
                info=torch.load(path,map_location="cpu",weights_only=True)
                if transfer:la.dtype=info["dtype"]
                if reference:la.seed=info["training_config"]["seed"]
                del info
            payload,net=load(model,device,la)
            runtime=Runtime(net,dict(h=payload["probe_h"],a=payload["probe_a"]),device,sorted(table.widths),
                enable=True,allow_graph=True,repeats=a.proposal_repeats)
            meta=dict(sha256=digest(path),schema=payload["schema"],training_dtype=payload["dtype"],
                dtype_transfer=payload["dtype"]!=a.dtype,seed=payload["training_config"]["seed"],metrics=payload["metrics"],
                corpus=payload.get("corpus"),validation=payload.get("validation"),proposal_runtime=runtime.report())
            return net,runtime,payload["vocab"],meta
        primary=predictor(a.checkpoint,a.allow_dtype_transfer) if a.stage!="diagnostic" else None
        reference=predictor(a.reference_checkpoint,a.allow_reference_dtype_transfer,True) if a.stage!="diagnostic" else None
        drafter=Drafter();prior={};skipped={}
        if a.stage!="diagnostic":
            parts=[]
            for label,texts in (("train",TRAIN),("calibration",CAL)):
                seq=[]
                for i,q in enumerate(texts[:a.retrieval_prompts]):
                    prompt=encode(q,chat=True)[0].tolist()
                    y,_=greedy(raw,prompt,a.retrieval_tokens,eos,sync)
                    seq.append((prompt,y));print(f"Retrieval {label} {i+1}/{a.retrieval_prompts} tokens={len(y)}",flush=True)
                parts.append(seq)
            prior,train=calibrate_retrieval(parts[1],parts[0],a.width)
            for prompt,y in train:drafter.observe(prompt+y)
            atomic_json(a.output_dir/"retrieval.json",dict(train=parts[0],calibration=parts[1],prior=prior,
                         note="Both independent calibration and training use EOS. No held-out reference tokens."))
        assistant_model=assistant_forward=assistant_snapshot=None
        if a.stage!="diagnostic" and a.assistant_model:
            # Load only after target verifier preflight. The draft's precision
            # is independent of the authoritative FP32 target.
            try:
                atok=AutoTokenizer.from_pretrained(a.assistant_model,revision=a.assistant_revision)
                if not tokenizer_compatible(tok,atok):raise ValueError("tokenizer ID tables or special tokens differ")
                free,_=torch.cuda.mem_get_info(device)
                if free<4*1024**3:raise ValueError("less than 4 GiB free before loading assistant")
                assistant_model=AutoModelForCausalLM.from_pretrained(a.assistant_model,revision=a.assistant_revision,
                    dtype=getattr(torch,a.assistant_dtype)).to(device).eval()
                assistant_forward=TargetForward(assistant_model,device,False,True)
                assistant_snapshot=make_snapshotter(assistant_model,encode("Assistant cache check."),"auto")
            except Exception as exc:
                skipped["assistant"]=f"{type(exc).__name__}: {str(exc)[:240]}"
                assistant_model=assistant_forward=assistant_snapshot=None;torch.cuda.empty_cache()
        elif a.stage!="diagnostic":
            skipped["assistant"]="No smaller compatible assistant configured"
        env=dict(model=a.model,dtype=a.dtype,requested_revision=a.model_revision,
            model_revision=getattr(model.config,"_commit_hash",None),resolved_revision=resolved_revision(a.model,a.model_revision),
            gpu=torch.cuda.get_device_name(device),torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,
            eos_ids=sorted(eos),selected=report["selected"],checkpoint_widths=sorted(cp.widths),
            predictor=primary[3] if primary else None,reference=reference[3] if reference else None,
            retrieval_sha256=digest(a.output_dir/"retrieval.json") if a.stage!="diagnostic" else None,
            assistant=dict(model=a.assistant_model,dtype=a.assistant_dtype,revision=resolved_revision(a.assistant_model,a.assistant_revision)) if assistant_model else None,
            verification_note="Empirical calibration and independent token audits; no universal exactness proof.")
        cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
        atomic_json(a.output_dir/"environment.json",env)
        def evaluate(suite,tasks,tokens,repeats,specs=None):
            specs=specs or {}
            names=["baseline","hf_greedy",*specs] if suite=="oracle" else ["baseline","hf_greedy","v271_local"]
            required=set(names)
            if suite!="oracle":
                if primary:names+=["v271_latent","v271_hybrid","v271_hybrid_full"]
                if reference:names+=["v271_reference_latent","v271_reference"]
                required.update(names)
                if suite!="fast":
                    names += [f"lookup_w{w}" for w in a.baseline_widths]
                    required.update(names)
                    if assistant_model:
                        names += ["assistant_w8"];required.add("assistant_w8")
                    if a.native_hf:
                        names+=["hf_prompt_lookup"]
                        if assistant_model:names+=["hf_assisted"]
            rows=[];expected=len(tasks)*repeats;started=time.monotonic();unavailable={}
            def run(name,prompt,n,truth=None):
                if name=="baseline":return greedy(raw,prompt,n,eos,sync)
                if name.startswith("hf_"):
                    ids=torch.tensor([prompt],device=device);sync();t=time.perf_counter();kw={}
                    if name=="hf_prompt_lookup":kw.update(prompt_lookup_num_tokens=max(a.baseline_widths)-1,max_matching_ngram_size=4)
                    elif name=="hf_assisted":kw["assistant_model"]=assistant_model
                    out=model.generate(input_ids=ids,do_sample=False,num_beams=1,use_cache=True,max_new_tokens=n,
                        eos_token_id=sorted(eos),pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else min(eos),**kw)
                    sync();y=out[0,len(prompt):].tolist()
                    return y,dict(seconds=time.perf_counter()-t,tokens=len(y),target_calls=None)
                if name in specs:
                    mode,w,f=specs[name];allowed=cp.widths if mode=="checkpoint" else verifier.selected
                    return benchmark(full,prompt,n,eos,snapshot.clone,truth,w,f,mode,cp,sync=sync,
                                     allowed_widths=allowed,round_verifier=verifier.round)
                if name.startswith("lookup_") or name=="assistant_w8":
                    draft=Assistant(assistant_forward,assistant_snapshot.clone) if name=="assistant_w8" else None
                    return compare(raw,prompt,n,eos,verifier,width=int(name.split("w")[-1]),assistant=draft,sync=sync)
                which=reference if name.startswith("v271_reference") else primary if name!="v271_local" else None
                args=copy.copy(a);args.source="latent" if name.endswith("_latent") else "combined"
                # Previous and improved predictors use the same controller settings.
                net,runtime,vocab,_=which if which else (None,None,[],None)
                return decode(model,torch.tensor([prompt],device=device),n,eos,drafter,net,runtime,vocab,prior,args,
                    full_table if name.endswith("_full") else table,snapshot,cp,round_verifier=verifier.round)
            warm=encode("A workshop notebook records simple measurements.",True)[0].tolist()
            warm_truth,_=greedy(raw,warm,16,eos,sync)
            for name in names:
                if name in skipped:unavailable[name]=skipped[name];required.discard(name);continue
                try:run(name,warm,16,warm_truth if name in specs else None)
                except Exception as exc:
                    if name in ("hf_prompt_lookup","hf_assisted","assistant_w8"):
                        unavailable[name]=skipped[name]=f"{type(exc).__name__}: {str(exc)[:240]}"
                        required.discard(name)
                        print(f"Optional baseline unavailable {name}: {unavailable[name]}",flush=True)
                        torch.cuda.empty_cache()
                    else:raise
            for i,(category,q,answer) in enumerate(tasks):
                prompt=encode(q,True,suite=="fast")[0].tolist()
                truth,_=greedy(raw,prompt,tokens,eos,sync)
                repstats=repetition(truth,eos,tokens)
                for rep in range(repeats):
                    row=dict(question=q,category=category,confirmation_topic=category if suite=="confirmation" else q,
                        repeat=rep,reference_ids=truth,repetition=repstats,prompt_tokens=len(prompt),
                        baseline_correct=correct(tok.decode(truth,skip_special_tokens=True),answer) if answer is not None else None)
                    order=names[(i+rep)%len(names):]+names[:(i+rep)%len(names)]
                    for name in order:
                        if name in unavailable:
                            row[name]=dict(seconds=None,error=unavailable[name],unsupported=True);row[name+"_exact"]=False;continue
                        try:
                            verifier.disabled.clear();before=verifier.routes.copy()
                            torch.cuda.reset_peak_memory_stats(device)
                            y,m=run(name,prompt,tokens,truth if name in specs else None)
                            m["routes"]=dict(verifier.routes-before)
                            m["peak_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
                            mismatch=first_mismatch(truth,y)
                            row[name]=m;row[name+"_ids"]=y;row[name+"_exact"]=mismatch is None and m.get("exact_control",True)
                            row[name+"_mismatch"]=mismatch
                            row[name+"_correct"]=correct(tok.decode(y,skip_special_tokens=True),answer) if answer is not None else None
                            if not row[name+"_exact"]:print(f"NOT EXACT {suite} {i+1} {name}: {mismatch or m.get('error')}",flush=True)
                        except Exception as exc:
                            if name=="baseline" or "out of memory" in str(exc).lower():raise
                            row[name]=dict(seconds=None,error=f"{type(exc).__name__}: {str(exc)[:240]}");row[name+"_exact"]=False
                    rows.append(row);summary=summarize(rows,names,expected,suite)
                    complete=len(rows)==expected
                    atomic_json(a.output_dir/(suite+".json"),dict(config=cfg,environment=env,suite=suite,expected=expected,
                        promptset_sha256=case_digest(suite) if suite in ("confirmation","longform","fast") else None,
                        eos_aware=True,token_limit=tokens,repeats=repeats,rows=rows,summary=summary,unavailable=unavailable,required=sorted(required),
                        strata=stratified(rows,names) if complete else {},
                        comparison=compare_to_controls(rows,names,expected,"v271_hybrid") if complete and primary else {}))
                    print(f"{suite} {len(rows)}/{expected} ETA={(time.monotonic()-started)*(expected-len(rows))/len(rows):.0f}s "+
                        " ".join(f"{n}={summary[n].get('speedup',0):.3f}x exact={summary[n]['all_exact']}" for n in names),flush=True)
            return all(summary[n]["all_exact"] for n in required) and all(summary[n]["all_exact"] for n in names if n not in unavailable)
        smoke=a.stage=="smoke";screen=a.stage=="screen";ok=True
        if a.stage=="diagnostic" or a.include_oracle:
            specs={}
            for mode,widths in (("full",verifier.selected),("checkpoint",cp.widths)):
                for w in sorted(set(widths)&{4,8,16,32,64,128}):
                    for f in (.5,1.):
                        specs[f"oracle_{mode}_w{w}_p{f:g}"]=(mode,w,f)
            ok=evaluate("oracle",oracle_cases()[:1 if smoke else 3],32 if smoke else a.oracle_tokens,1 if smoke else 2,specs) and ok
        if a.stage!="diagnostic":
            ok=evaluate("fast",fast_cases()[:2 if smoke else 50],32 if smoke else 64,1) and ok
            ok=evaluate("confirmation",research_cases("confirmation")[:2 if smoke else 10 if screen else 50],
                        32 if smoke else a.confirmation_tokens,1 if smoke or screen else a.confirmation_repeats) and ok
            ok=evaluate("longform",research_cases("longform")[:2 if smoke else 4 if screen else 20],
                        64 if smoke else a.longform_tokens,a.longform_repeats) and ok
        atomic_json(a.output_dir/"finished.json",dict(all_exact=ok,stage=a.stage,routes=dict(verifier.routes),unavailable=skipped,
                                                        checkpoint_widths=sorted(cp.widths)))
        if not ok:raise SystemExit(2)

if __name__=="__main__":main()
