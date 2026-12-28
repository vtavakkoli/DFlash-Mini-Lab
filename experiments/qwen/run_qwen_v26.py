"""V26: prefix-survival speculative decoding, replay checkpoints and graph drafter."""
import hashlib
import json
import time
from pathlib import Path
from experiments.qwen.qwen_v24_verify import CostTable
from experiments.qwen.qwen_v24_decode import decode as reference_decode,TargetForward
from experiments.qwen.qwen_v25_verify import cuda_profile,route
from experiments.qwen.qwen_v26_checkpoint import PrefixCheckpointer,PrefixCostTable,profile_checkpoints
from experiments.qwen.qwen_v26_decode import decode
from experiments.qwen.qwen_v26_inference import Runtime
from experiments.qwen.qwen_v26_train import train,load
from experiments.qwen.qwen_v26_corpus import CONFIRM_TOPICS,CONFIRM_TEMPLATES,confirmation_cases
from experiments.qwen.qwen_v24_train import atomic_json,proposal_latency
from experiments.qwen.qwen_v23_spectral import compression_report
from experiments.qwen.run_qwen_v25 import parser as v25_parser,check_args,run_profile,paired_interval
from experiments.qwen.run_qwen_v20 import make_snapshotter
from experiments.qwen.run_qwen_v19 import first_mismatch

METHODS=("v26_greedy","v25_reference","v26_prefix","v26_adaptive","v26_shared","v26_sparse","v26_packed",
         "v26_eager","v26_no_checkpoint","v26_no_bypass","v26_fixed")


def parser():
    p=v25_parser();p.description=__doc__
    for action in p._actions:
        if action.dest=="methods":action.choices=METHODS;action.default=list(METHODS)
    p.set_defaults(checkpoint="logs/v26-latent.pt",output="logs/v26.json",teacher_tokens=131072,
        teacher_max_new=256,train_steps=2000,finetune_steps=1000,profile_widths=[2,3,4,5,8,9,16,32],seed=2601)
    p.add_argument("--model-revision",help="Optional immutable target repository commit")
    p.add_argument("--free-weight",type=float,default=.7)
    p.add_argument("--survival-weight",type=float,default=.5)
    p.add_argument("--corpus-file",help="Optional local document-grouped natural-language JSONL")
    p.add_argument("--checkpoint-mode",choices=["auto","off"],default="auto")
    p.add_argument("--checkpoint-max-width",type=int,default=9)
    p.add_argument("--checkpoint-budget-mb",type=int,default=256)
    p.add_argument("--proposal-backend",choices=["auto","eager","fused"],default="auto",
                   help="auto tries fused and graphs; fused tries fusion without graphs")
    p.add_argument("--sync-phases",action="store_true",help="Synchronized phase diagnostic; ineligible for speed claims")
    p.add_argument("--proposal-profile-repeats",type=int,default=12)
    return p


def check_v26_args(p,a):
    import math
    check_args(p,a)
    if (not all(math.isfinite(x) for x in (a.hidden_weight,a.teacher_force,a.free_weight,a.survival_weight))
        or not 0<=a.hidden_weight<=10 or not 0<=a.teacher_force<=1
        or not 0<=a.free_weight<=1 or not 0<=a.survival_weight<=10
        or not 2<=a.checkpoint_max_width<=32 or a.checkpoint_budget_mb<1 or a.proposal_profile_repeats<3):
        p.error("invalid V26 objective or runtime options")
    if a.corpus_file and not Path(a.corpus_file).is_file():p.error("local corpus file does not exist")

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
        optimized=sum(r["v26_greedy"]["seconds"] for r in rows) if "v26_greedy" in methods else btime
        # The optimized greedy control separates a verifier optimization from
        # a speculative decoding gain. Repeated timing is clustered by prompt.
        ci=paired_interval(rows,name,"v26_greedy" if "v26_greedy" in methods else "baseline",
                           draws=1000) if len(rows)==expected else None
        eligible=bool(all_exact and not regressions and accepted>0 and btime>seconds
                      and ("v26_greedy" not in methods or all(r["v26_greedy_exact"] for r in rows))
                      and optimized>seconds and len(rows)==expected
                      and not any(s.get("forced_probes",0) for s in sources.values()))
        confirmation=bool(suite=="confirmation" and name=="v26_adaptive" and eligible
                          and ci and ci["low"]>1 and ci["prompts"]>=50 and ci["clusters"]>=10
                          and all(sum(x["question"]==r["question"] for x in rows)>=2 for r in rows)
                          and "v26_greedy" in methods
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
            recurrent_kernel_calls=sum(m.get("recurrent_kernel_calls",0) for m in group),
            checkpoint_kernel_calls=sum(m.get("checkpoint_kernel_calls",0) for m in group),
            checkpoint_failures=sum(m.get("checkpoint_failures",0) for m in group),
            checkpoint_commits=sum(x.get("checkpoint_commits",0) for x in sources.values()),
            replay_tokens_avoided=sum(x.get("replay_tokens_avoided",0) for x in sources.values()),
            context_gate_skips=sum(m.get("context_gate_skips",0) for m in group),
            gate_queries=sum(m.get("gate_queries",0) for m in group),
            cooldown_skips=sum(m.get("cooldown_skips",0) for m in group),
            phase_seconds={k:sum(m.get("phase_seconds",{}).get(k,0) for m in group)
                for k in {k for m in group for k in m.get("phase_seconds",{})}},
            proposal_backend_calls={k:sum(m.get("proposal_backend_calls",{}).get(k,0) for m in group)
                for k in {k for m in group for k in m.get("proposal_backend_calls",{})}},
            horizon_counts={k:sum(m.get("horizon_counts",{}).get(k,0) for m in group)
                for k in {k for m in group for k in m.get("horizon_counts",{})}})
    for name,control,flag in (
        ("v26_prefix","v25_reference","prefix_objective"),("v26_adaptive","v26_prefix","controller"),
        ("v26_adaptive","v26_eager","fusion_graph"),("v26_adaptive","v26_no_checkpoint","checkpoint"),
        ("v26_adaptive","v26_no_bypass","bypass"),("v26_adaptive","v26_fixed","adaptive_horizon"),
        ("v26_shared","v26_adaptive","shared_teacher"),("v26_packed","v26_sparse","packed")):
        if name not in out or control not in out:continue
        x,y=out[name],out[control]
        ci=paired_interval(rows,name,control) if len(rows)==expected else None
        x["speedup_vs_"+control]=x["speedup"]/y["speedup"]
        x["paired_interval_vs_"+control]=ci
        contribution=True
        if flag=="checkpoint":contribution=x["replay_tokens_avoided"]>0 and x["checkpoint_failures"]==0
        if flag=="fusion_graph":contribution=any(v>0 for k,v in x["proposal_backend_calls"].items() if k!="eager")
        if flag=="bypass":contribution=x["context_gate_skips"]>0
        if flag=="adaptive_horizon":contribution=len(x["horizon_counts"])>1
        if flag in ("prefix_objective","shared_teacher","packed"):
            contribution=x["direct_accepted"]>0 and not any(m["sources"].get(k,{}).get("proposed",0)
                for m in (x,y) for k in ("local","ngram"))
        x["eligible_for_"+flag+"_increment_claim"]=bool(x["eligible_for_speedup_claim"] and y["all_exact"]
            and ci and ci["low"]>1 and contribution)
    if any(m.get("timing_mode")=="synchronized_diagnostic" for r in rows for m in
            (r[name] for name in methods)):
        for x in out.values():
            for key in list(x):
                if key.startswith("eligible_for_") or key=="independent_confirmation_pass":x[key]=False
    return out

def main():
    p=parser();a=p.parse_args();check_v26_args(p,a)
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from experiments.qwen.run_qwen_v15 import Drafter,PROMPTS
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v17 import suite as standard_suite
    from experiments.qwen.run_qwen_v18 import decode as classic_decode
    device=torch.device("cuda",a.gpu);torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"[GPU {a.gpu}] Loading {a.model} ({a.dtype})",flush=True)
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.model_revision)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.model_revision,dtype=getattr(torch,a.dtype)).to(device).eval()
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
        train(model,tok,device,eos,a,encode);print("V26 training and calibration complete",flush=True);return
    cuda_report,dispatch=cuda_profile(model,tok,device,snap,a)
    cuda_path=Path(a.output).with_suffix(".cuda.json")
    atomic_json(cuda_path,cuda_report)
    original_report=run_profile(model,tok,device,snap,a);report=original_report
    if dispatch:
        with route(dispatch):candidate=run_profile(model,tok,device,snap,a)
        bad=set(map(tuple,candidate["disabled"]))-set(map(tuple,original_report["disabled"]))
        if bad:
            cuda_report["transactional_rejection"]=sorted(bad);dispatch=None
            cuda_report.update(selected_backend="original",selected_widths=[])
        else:report=candidate
        atomic_json(cuda_path,cuda_report)
    checkpointer=PrefixCheckpointer(model,device,snap,a.checkpoint_budget_mb)
    start=time.monotonic()
    ck_rows=profile_checkpoints(model,tok,device,snap,a,checkpointer,TargetForward(model,device,True,a.last_logits))
    checkpoint_report=dict(widths=sorted(checkpointer.widths),reason=checkpointer.reason,
                           rows=ck_rows,seconds=time.monotonic()-start,budget_mb=a.checkpoint_budget_mb)
    atomic_json(Path(a.output).with_suffix(".checkpoint.json"),checkpoint_report)
    report=dict(report,rounds=report["rounds"]+ck_rows)
    profile_path=Path(a.output).with_suffix(".profile.json")
    atomic_json(profile_path,dict(selected=report,original=original_report,cuda=cuda_report,checkpoint=checkpoint_report))
    print(f"CUDA dispatch: {cuda_report['selected_backend']} {cuda_report['selected_widths']}; "
          f"prefix checkpoints: {checkpoint_report['widths']} ({checkpoint_report['reason']})",flush=True)
    if a.profile_only:
        atomic_json(a.output,dict(selected=report,original=original_report,cuda=cuda_report,checkpoint=checkpoint_report));return
    if a.reuse_checkpoint:payload,nets=load(model,device,a)
    else:payload,nets=train(model,tok,device,eos,a,encode)
    vocab=payload["vocab"];probe=dict(h=payload["proposal_probe_h"],a=payload["proposal_probe_a"])
    from experiments.qwen.qwen_v25_kernels import packed_net
    packed,packed_reason=packed_net(nets["sparse"],probe,device)
    if packed is not None:nets["packed"]=packed
    print(f"Worker packed kernel: {packed_reason}",flush=True)
    methods=list(dict.fromkeys(a.methods))
    if "v26_greedy" not in methods:methods.insert(0,"v26_greedy")
    if "v26_packed" in methods and packed is None:methods.remove("v26_packed")
    if a.suite=="confirmation":a.explore_neural=0;a.explore_retrieval=0
    keymap={"v25_reference":"v25","v26_prefix":"prefix","v26_adaptive":"prefix","v26_eager":"prefix",
        "v26_no_checkpoint":"prefix","v26_no_bypass":"prefix","v26_fixed":"prefix",
        "v26_shared":"shared","v26_sparse":"sparse","v26_packed":"packed"}
    runtime_keys={keymap[n] for n in methods if n not in ("v26_greedy","v25_reference","v26_prefix")}
    runtimes={k:Runtime(nets[k],probe,device,a.profile_widths,
                   enable=a.proposal_backend!="eager",allow_graph=a.proposal_backend=="auto",
                   repeats=a.proposal_profile_repeats) for k in sorted(runtime_keys)}
    runtime_costs={k:proposal_latency(nets[k],probe,device) for k in {"v25","prefix"}}
    retrieval=Drafter()
    for prompt,generated in payload["train_sequences"]:retrieval.observe(prompt+generated)
    legacy=a.suite=="legacy"
    if legacy:eos=set()
    tasks=([("legacy",q,None) for q in PROMPTS] if legacy else cases() if a.suite=="fast" else
           confirmation_cases() if a.suite=="confirmation" else standard_suite(a.suite))[:a.limit]
    expected=len(tasks)*a.repeats
    if not expected:raise ValueError("empty evaluation")
    if a.suite=="fast" and a.limit>=50 and len(tasks)!=50:raise ValueError("FastEval-50 must contain 50 distinct cases")
    digest=hashlib.sha256()
    with open(a.checkpoint,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
    metadata=dict(checkpoint_sha256=digest.hexdigest(),gpu_name=torch.cuda.get_device_name(device),
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,transformers_version=transformers.__version__,
        model_revision=getattr(model.config,"_commit_hash",None),snapshot_reason=snap.reason,
        architecture=payload["architecture"],training_config=payload["training_config"],heldout=payload["validation"],
        runtime_proposal_latency=runtime_costs,runtime_optimization={k:r.report() for k,r in runtimes.items()},
        profile=str(profile_path),cuda_dispatch=cuda_report,checkpoint_preflight=checkpoint_report,packed_preflight=packed_reason,
        primary_confirmation_method="v26_adaptive",corpus=payload["corpus"],
        confirmation_prompts_sha256=hashlib.sha256(json.dumps(confirmation_cases()).encode()).hexdigest(),
        timing_mode="synchronized_diagnostic" if a.sync_phases else "wall_boundaries",
        phase_note="Default phase wall intervals partition measured elapsed time; asynchronous copy work may be charged to later synchronized operations.")
    if packed is not None:metadata["runtime_packed"]={"context":packed.context[1].report(),"vocabulary":packed.out.report()}
    metadata["runtime_sparse"]=compression_report(nets["sparse"])
    # Cache tables; rebuild only when an actual runtime checkpoint failure
    # disables a previously approved width. No repeated construction in hot loop.
    original_table=CostTable(original_report)
    plain_table=PrefixCostTable(report,checkpoint=False)
    reference_table=CostTable(dict(report,rounds=[r for r in report["rounds"] if r["mode"]!="checkpoint"]))
    table_cache={}
    def current_table():
        allowed=tuple(sorted(checkpointer.widths))
        if allowed not in table_cache:
            table_cache[allowed]=PrefixCostTable(dict(report,rounds=[r for r in report["rounds"]
                if r["mode"]!="checkpoint" or r["width"] in allowed]))
        return table_cache[allowed]
    def run(name,ids,n):
        if name=="baseline":return classic_decode(model,ids,n,eos,None,a.width,"baseline")
        if name=="v26_greedy":
            return decode(model,ids,n,eos,retrieval,None,None,vocab,payload["retrieval"],a,
                          original_table,snap,greedy_only=True)
        key=keymap[name];net=nets[key]
        before=dispatch.hits if dispatch else 0
        with route(dispatch):
            if name in ("v25_reference","v26_prefix"):
                # Objective-only matched comparison on the original V25 policy.
                result,stats=reference_decode(model,ids,n,eos,retrieval,net,vocab,payload["retrieval"],a,
                    reference_table,snap,neural_cost=runtime_costs[key]["p90_ms"]/1000)
            else:
                cp=None if name=="v26_no_checkpoint" else checkpointer
                result,stats=decode(model,ids,n,eos,retrieval,net,runtimes[key],vocab,payload["retrieval"],a,
                    plain_table if cp is None else current_table(),snap,cp,
                    bypass=name!="v26_no_bypass",adaptive=name!="v26_fixed",force_eager=name=="v26_eager")
        stats["recurrent_kernel_calls"]=dispatch.hits-before if dispatch else 0
        return result,stats
    rows=[];started=time.monotonic()
    for i,(category,q,answer) in enumerate(tasks):
        ids=encode(q,not legacy,a.suite=="fast")
        for rep in range(a.repeats):
            order=["baseline"]+methods;shift=(i+rep)%len(order);order=order[shift:]+order[:shift]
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
            rows.append(row);summary=summarize(rows,methods,expected,a.suite)
            metadata["checkpoint_runtime_widths"]=sorted(checkpointer.widths)
            atomic_json(a.output,dict(config=vars(a),environment=metadata,summary=summary,rows=rows))
            scores=" ".join(f"{n}={summary[n]['speedup_vs_optimized_greedy']:.3f}x exact={row[n+'_exact']}" for n in methods)
            print(f"{a.suite} {len(rows)}/{expected} {scores} ETA={(time.monotonic()-started)*(expected-len(rows))/len(rows):.0f}s",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if any(not v["all_exact"] or v["regressions"] for v in summary.values()):raise SystemExit(2)

if __name__=="__main__":main()
