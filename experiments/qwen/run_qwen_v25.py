"""V25: causal spectral multi-token prediction with CUDA verification preflight."""
import argparse
import json
import statistics
import time
from pathlib import Path
from experiments.qwen.qwen_v24_verify import CostTable
from experiments.qwen.qwen_v24_decode import decode
from experiments.qwen.qwen_v25_verify import cuda_profile,route
from experiments.qwen.qwen_v25_train import train,load
from experiments.qwen.qwen_v25_corpus import CONFIRM_TOPICS,CONFIRM_TEMPLATES,confirmation_cases
from experiments.qwen.qwen_v24_train import atomic_json,proposal_latency
from experiments.qwen.qwen_v23_spectral import compression_report
from experiments.qwen.run_qwen_v24 import parser as v24_parser,check_args,run_profile,paired_interval
from experiments.qwen.run_qwen_v20 import make_snapshotter,Config,decode_v20
from experiments.qwen.run_qwen_v19 import GateConfig,decode_v19,first_mismatch

METHODS=("v19","v20","v25_greedy","v25_original","v25_parallel","v25_logits","v25_causal","v25_sparse","v25_packed")


def parser():
    p=v24_parser()
    p.description=__doc__
    # Inherit validated numerical CLI options but keep V25 paths/methods.
    for action in p._actions:
        if action.dest=="methods":action.choices=METHODS;action.default=list(METHODS)
    p.set_defaults(checkpoint="logs/v25-latent.pt",output="logs/v25.json",
                   teacher_tokens=65536,teacher_max_new=256,shortlist=8192,
                   train_steps=2000,finetune_steps=1000,calibration_steps=300,
                   profile_widths=[2,3,4,5,8,9,16,32,64,128])
    p.add_argument("--hidden-weight",type=float,default=.5)
    p.add_argument("--teacher-force",type=float,default=.8)
    p.add_argument("--verify-backend",choices=["auto","original","triton","native"],default="auto")
    p.add_argument("--trace-cuda",action="store_true",help="Export separate PyTorch CUDA kernel trace")
    return p

def summarize(rows,methods,expected,suite):
    if not rows:return {}
    btime=sum(r["baseline"]["seconds"] for r in rows)
    btoken=sum(r["baseline"]["tokens"] for r in rows)
    btps=btoken/btime
    out={}
    for name in methods:
        group=[r[name] for r in rows]
        seconds=sum(m["seconds"] for m in group)
        tokens=sum(m["tokens"] for m in group)
        accepted=sum(m["accepted"] for m in group);proposed=sum(m["proposed"] for m in group)
        all_exact=all(r[name+"_exact"] for r in rows)
        regressions=sum(bool(r["baseline_correct"] and not r[name+"_correct"]) for r in rows)
        sources={};mode_counts={}
        for m in group:
            for source,stats in m.get("sources",{}).items():
                s=sources.setdefault(source,{})
                for k,v in stats.items():
                    if isinstance(v,(int,float)):
                        s[k]=max(s.get(k,0),v) if k=="max_draft" else s.get(k,0)+v
            for k,v in m.get("verification_modes",{}).items():mode_counts[k]=mode_counts.get(k,0)+v
        dense_accepted=sources.get("direct",{}).get("accepted",0)
        dense_proposed=sources.get("direct",{}).get("proposed",0)
        optimized=sum(r["v25_greedy"]["seconds"] for r in rows) if "v25_greedy" in methods else btime
        # The optimized greedy control separates a verifier optimization from
        # a speculative decoding gain. Repeated timing is clustered by prompt.
        ci=paired_interval(rows,name,"v25_greedy" if "v25_greedy" in methods else "baseline",
                           draws=1000) if len(rows)==expected else None
        eligible=bool(all_exact and not regressions and accepted>0 and btime>seconds
                      and ("v25_greedy" not in methods or all(r["v25_greedy_exact"] for r in rows))
                      and optimized>seconds and len(rows)==expected
                      and not any(s.get("forced_probes",0) for s in sources.values()))
        confirmation=bool(suite=="confirmation" and name=="v25_causal" and eligible
                          and ci and ci["low"]>1 and ci["prompts"]>=50 and ci["clusters"]>=10
                          and all(sum(x["question"]==r["question"] for x in rows)>=2 for r in rows)
                          and "v25_greedy" in methods
                          and dense_accepted>0
                          and sum(s.get("forced_probes",0) for s in sources.values())==0)
        out[name]=dict(completed=len(rows),expected=expected,all_exact=all_exact,speedup=btime/seconds,
            speedup_vs_optimized_greedy=optimized/seconds,baseline_tps=btps,tps=tokens/seconds,
            accepted=accepted,proposed=proposed,acceptance=accepted/max(1,proposed),
            target_calls=sum(m["target_calls"] for m in group),
            baseline_target_calls=sum(r["baseline"]["target_calls"] for r in rows),
            baseline_accuracy=sum(bool(r["baseline_correct"]) for r in rows)/len(rows) if suite=="fast" else None,
            accuracy=sum(bool(r[name+"_correct"]) for r in rows)/len(rows) if suite=="fast" else None,
            regressions=regressions,eligible_for_speedup_claim=eligible,
            independent_confirmation_pass=confirmation,
            direct_contribution_measured=dense_accepted>0,
            eligible_for_2x_confirmation=bool(confirmation and ci["low"]>=2),
            paired_95pct_interval_vs_optimized_greedy=ci,
            direct_accepted=dense_accepted,direct_proposed=dense_proposed,
            direct_acceptance=dense_accepted/max(1,dense_proposed),
            sources=sources,verification_modes=mode_counts,
            recurrent_kernel_calls=sum(m.get("recurrent_kernel_calls",0) for m in group))
    # Fixed primary causal method; packed and original-path controls are
    # secondary ablations, never substituted after looking at confirmation.
    for name,control in (("v25_causal","v25_parallel"),("v25_causal","v25_logits"),
                         ("v25_causal","v25_original"),("v25_packed","v25_sparse")):
        if name in out and control in out:
            out[name]["speedup_vs_"+control]=out[name]["speedup"]/out[control]["speedup"]
            out[name]["paired_interval_vs_"+control]=paired_interval(rows,name,control) if len(rows)==expected else None
    for name,control,flag in (("v25_causal","v25_parallel","causal"),
            ("v25_causal","v25_logits","hidden_distillation"),("v25_causal","v25_original","recurrent"),
            ("v25_packed","v25_sparse","packed")):
        if name in out and control in out:
            x,y=out[name],out[control]
            ci=x["paired_interval_vs_"+control]
            # An increment claim additionally requires measurable contribution
            # from that component, matched controls and a positive interval.
            retrieval_free=not any(m["sources"].get(k,{}).get("proposed",0)
                for m in (x,y) for k in ("local","ngram"))
            x["eligible_for_"+flag+"_increment_claim"]=bool(x["eligible_for_speedup_claim"]
                and y["all_exact"] and ci and ci["low"]>1 and
                (x["recurrent_kernel_calls"]>0 if flag=="recurrent" else
                 x["direct_accepted"]>0 and retrieval_free))
    return out

def main():
    p=parser();a=p.parse_args();check_args(p,a)
    if not 0<=a.teacher_force<=1 or not 0<=a.hidden_weight<=10:p.error("invalid distillation settings")
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from experiments.qwen.run_qwen_v15 import Drafter,PROMPTS
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v17 import suite as standard_suite
    from experiments.qwen.run_qwen_v18 import decode as classic_decode
    device=torch.device("cuda",a.gpu)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"[GPU {a.gpu}] Loading {a.model} ({a.dtype})",flush=True)
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id
    eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:eos.add(tok.eos_token_id)
    def encode(q,chat=False,fast=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([{"role":"user","content":q+(" Answer with only the answer, no explanation." if fast else "")}],
                               tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok(q,return_tensors="pt",add_special_tokens=not chat).input_ids.to(device)
    snap=make_snapshotter(model,encode("Cached sequential timing check."),a.snapshot_mode)
    print(f"Snapshot: {snap.reason}",flush=True)
    if a.train_only:
        train(model,tok,device,eos,a,encode)
        print("V25 training and calibration complete",flush=True);return
    cuda_report,dispatch=cuda_profile(model,tok,device,snap,a)
    cuda_path=Path(a.output).with_suffix(".cuda.json")
    atomic_json(cuda_path,cuda_report)
    print(f"CUDA dispatch: {cuda_report['selected_backend']} widths={cuda_report['selected_widths']}",flush=True)
    original_report=run_profile(model,tok,device,snap,a)
    report=original_report
    if dispatch:
        with route(dispatch):
            candidate=run_profile(model,tok,device,snap,a)
        # Reject the entire alternative path if a formerly safe mode fails.
        original_bad=set(map(tuple,original_report["disabled"]))
        candidate_bad=set(map(tuple,candidate["disabled"]))
        if candidate_bad-original_bad:
            cuda_report["transactional_rejection"]=sorted(candidate_bad-original_bad)
            dispatch=None
            cuda_report["selected_backend"]="original"
            cuda_report["selected_widths"]=[]
            atomic_json(cuda_path,cuda_report)
        else:report=candidate
    profile_path=Path(a.output).with_suffix(".profile.json")
    atomic_json(profile_path,dict(selected=report,original=original_report,cuda=cuda_report))
    if a.profile_only:
        atomic_json(a.output,dict(selected=report,original=original_report,cuda=cuda_report))
        return
    if a.reuse_checkpoint:payload,nets=load(model,device,a)
    else:payload,nets=train(model,tok,device,eos,a,encode)
    table=CostTable(report);original_table=CostTable(original_report)
    print(f"Enabled widths={table.widths} disabled={table.disabled}",flush=True)
    vocab=payload["vocab"]
    probe=dict(h=payload["proposal_probe_h"],a=payload["proposal_probe_a"])
    from experiments.qwen.qwen_v25_kernels import packed_net
    packed,packed_reason=packed_net(nets["sparse"],probe,device)
    if packed is not None:nets["packed"]=packed
    # Do not silently fall back under the packed method label.
    print(f"Worker packed kernel: {packed_reason}",flush=True)
    runtime_costs={key:proposal_latency(net,probe,device) for key,net in nets.items()}
    print(f"Worker proposal timings: {json.dumps(runtime_costs)}",flush=True)
    retrieval=Drafter()
    for prompt,generated in payload["train_sequences"]:retrieval.observe(prompt+generated)
    legacy=a.suite=="legacy"
    if legacy:eos=set()
    tasks=([("legacy",q,None) for q in PROMPTS] if legacy else cases() if a.suite=="fast" else
           confirmation_cases() if a.suite=="confirmation" else standard_suite(a.suite))[:a.limit]
    methods=list(dict.fromkeys(a.methods))
    if "v25_greedy" not in methods:methods.insert(0,"v25_greedy")
    if "v25_packed" in methods and packed is None:methods.remove("v25_packed")
    expected=len(tasks)*a.repeats
    if not expected:raise ValueError("empty evaluation")
    # Confirmation defaults to no exploratory probes. The evaluation policy
    # and principal method are fixed before confirmation is run.
    if a.suite=="confirmation":
        a.explore_neural=0;a.explore_retrieval=0
    if a.suite=="fast" and a.limit>=50 and len(tasks)!=50:
        raise ValueError("FastEval-50 must contain 50 distinct cases")
    import hashlib
    digest=hashlib.sha256()
    with open(a.checkpoint,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
    metadata=dict(checkpoint_sha256=digest.hexdigest(),gpu_name=torch.cuda.get_device_name(device),torch_version=torch.__version__,
        cuda_version=torch.version.cuda,transformers_version=transformers.__version__,
        model_revision=getattr(model.config,"_commit_hash",None),snapshot_reason=snap.reason,
        architecture=payload["architecture"],training_config=payload["training_config"],
        heldout=payload["validation"],runtime_proposal_latency=runtime_costs,profile=str(profile_path),profile_disabled=table.disabled,
        profile_seconds=report["seconds"],last_logits=a.last_logits,
        primary_confirmation_method="v25_causal",cuda_dispatch=cuda_report,packed_preflight=packed_reason,corpus=payload["corpus"],confirmation_prompts_sha256=__import__("hashlib").sha256(
            json.dumps(confirmation_cases()).encode()).hexdigest())
    rows=[];started=time.monotonic()
    def run(name,ids,n):
        if name=="baseline":return classic_decode(model,ids,n,eos,None,a.width,"baseline")
        if name=="v19":return decode_v19(model,ids,n,eos,retrieval,GateConfig(width=a.width))
        if name=="v20":return decode_v20(model,ids,n,eos,retrieval,Config(width=a.width),snap)
        greedy=name=="v25_greedy"
        key={"v25_original":"causal","v25_parallel":"parallel","v25_logits":"causal_logits","v25_causal":"causal","v25_sparse":"sparse","v25_packed":"packed"}.get(name)
        net=nets[key] if key else None
        cost=runtime_costs[key]["p90_ms"]/1000 if key else 0.
        chosen=None if greedy or name=="v25_original" else dispatch
        use_table=original_table if chosen is None else table
        before=chosen.hits if chosen else 0
        with route(chosen):
            result,stats=decode(model,ids,n,eos,retrieval,net,vocab,payload["retrieval"],a,use_table,snap,
                               greedy_only=greedy,neural_cost=cost)
        stats["recurrent_kernel_calls"]=chosen.hits-before if chosen else 0
        return result,stats
    for i,(category,q,answer) in enumerate(tasks):
        ids=encode(q,not legacy,a.suite=="fast")
        for rep in range(a.repeats):
            order=["baseline"]+methods
            shift=(i+rep)%len(order);order=order[shift:]+order[:shift]
            if not rows:
                for name in order:run(name,ids,min(8,a.tokens))
            row=dict(question=q,category=category,answer=answer,repeat=rep,order=order)
            if a.suite=="confirmation":row["confirmation_topic"]=CONFIRM_TOPICS[i//len(CONFIRM_TEMPLATES)]
            for name in order:
                y,m=run(name,ids,a.tokens)
                row[name]=m;row[name+"_ids"]=y;row[name+"_text"]=tok.decode(y,skip_special_tokens=True)
                row[name+"_correct"]=correct(row[name+"_text"],answer) if answer is not None else None
            for name in methods:
                mismatch=first_mismatch(row["baseline_ids"],row[name+"_ids"])
                row[name+"_exact"]=mismatch is None;row[name+"_mismatch"]=mismatch
                if mismatch:print(f"EXACTNESS FAILURE {name} case={i+1} {mismatch}",flush=True)
            rows.append(row)
            summary=summarize(rows,methods,expected,a.suite)
            metadata["runtime_sparse"]=compression_report(nets["sparse"])
            if packed is not None:
                metadata["runtime_packed"]={"context":packed.context[1].report(),"vocabulary":packed.out.report()}
            atomic_json(a.output,dict(config=vars(a),environment=metadata,summary=summary,rows=rows))
            scores=" ".join(f"{n}={summary[n]['speedup']:.3f}x exact={row[n+'_exact']}" for n in methods)
            print(f"{a.suite} {len(rows)}/{expected} {scores} ETA={(time.monotonic()-started)*(expected-len(rows))/len(rows):.0f}s",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if any(not v["all_exact"] or v["regressions"] for v in summary.values()):raise SystemExit(2)


if __name__=="__main__":main()

