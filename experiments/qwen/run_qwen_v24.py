"""V24.0-5: profile, guarded chunk commits, direct logit KD, spectral drafter,
measured cost controller, and independent paired confirmation on CUDA."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path
from experiments.qwen.qwen_v24_verify import profile,CostTable
from experiments.qwen.qwen_v24_decode import TargetForward,decode
from experiments.qwen.qwen_v24_train import train,load,atomic_json,proposal_latency
from experiments.qwen.qwen_v23_spectral import compression_report,SpectralConfig
from experiments.qwen.run_qwen_v20 import make_snapshotter,Config,decode_v20
from experiments.qwen.run_qwen_v19 import GateConfig,decode_v19,first_mismatch

METHODS=("v19","v20","v24_greedy","v24_hard","v24_dense","v24_full","v24_sparse")
CONFIRMATION_TOPICS=("acoustic damping","glacial erosion","semaphore signaling",
    "urban heat islands","graph coloring","hydraulic pumps","bookbinding",
    "photosynthesis","ceramic glazes","behavioral economics")
CONFIRMATION_TEMPLATES=("Explain {} to a curious beginner with two examples.",
    "Write a practical guide to {}.","Describe the historical development and modern use of {}.",
    "Compare common misconceptions about {} with the facts.",
    "Write a clear technical explanation of {} and its limitations.")


def confirmation_cases():
    return [("confirmation",t.format(x),None) for x in CONFIRMATION_TOPICS for t in CONFIRMATION_TEMPLATES]


def paired_interval(rows,name,baseline="baseline",draws=1000,seed=2405):
    """Prompt-cluster bootstrap (repeats stay together), ratio of elapsed time.
    Descriptive CI, not a population-wide guarantee or multiple-test correction."""
    groups={}
    for r in rows:
        group=groups.setdefault(r.get("confirmation_topic",r["question"]),[0.,0.])
        group[0]+=r[baseline]["seconds"];group[1]+=r[name]["seconds"]
    pairs=list(groups.values())
    if not pairs:return None
    rng=random.Random(seed)
    vals=[]
    for _ in range(draws):
        sample=rng.choices(pairs,k=len(pairs))
        vals.append(sum(x[0] for x in sample)/max(1e-12,sum(x[1] for x in sample)))
    vals.sort()
    return dict(low=vals[int(.025*draws)],high=vals[min(draws-1,int(.975*draws))],prompts=len({r["question"] for r in rows}),clusters=len(pairs),draws=draws)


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
        optimized=sum(r["v24_greedy"]["seconds"] for r in rows) if "v24_greedy" in methods else btime
        # The optimized greedy control separates a verifier optimization from
        # a speculative decoding gain. Repeated timing is clustered by prompt.
        ci=paired_interval(rows,name,"v24_greedy" if "v24_greedy" in methods else "baseline",
                           draws=1000) if len(rows)==expected else None
        eligible=bool(all_exact and not regressions and accepted>0 and btime>seconds
                      and ("v24_greedy" not in methods or all(r["v24_greedy_exact"] for r in rows))
                      and optimized>seconds and len(rows)==expected)
        confirmation=bool(suite=="confirmation" and name=="v24_sparse" and eligible
                          and ci and ci["low"]>1 and ci["prompts"]>=50 and ci["clusters"]>=10
                          and all(sum(x["question"]==r["question"] for x in rows)>=2 for r in rows)
                          and "v24_greedy" in methods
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
            sources=sources,verification_modes=mode_counts)
    if "v24_sparse" in out and "v24_dense" in out:
        s=out["v24_sparse"];d=out["v24_dense"]
        s["speedup_vs_v24_dense"]=s["speedup"]/d["speedup"]
        s["spectral_increment_interval"]=paired_interval(rows,"v24_sparse","v24_dense") if len(rows)==expected else None
        s["eligible_for_spectral_increment_claim"]=bool(s["eligible_for_speedup_claim"] and d["all_exact"]
            and s["direct_accepted"]>0 and s["spectral_increment_interval"]
            and s["spectral_increment_interval"]["low"]>1
            and not any(x.get("forced_probes",0) for x in s["sources"].values())
            and not any(x.get("forced_probes",0) for x in d["sources"].values())
            and not any(v["sources"].get(k,{}).get("proposed",0) for v in (s,d) for k in ("local","ngram")))
    return out


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--suite",choices=["fast","generation","long","legacy","confirmation"],default="fast")
    p.add_argument("--source",choices=["combined","latent"],default="combined")
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--tokens",type=int,default=256);p.add_argument("--limit",type=int,default=50)
    p.add_argument("--repeats",type=int,default=1);p.add_argument("--width",type=int,default=128)
    p.add_argument("--teacher-tokens",type=int,default=32768)
    p.add_argument("--teacher-max-new",type=int,default=192)
    p.add_argument("--teacher-stride",type=int,default=2)
    p.add_argument("--teacher-topk",type=int,default=32)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--kd-weight",type=float,default=.5)
    p.add_argument("--shortlist",type=int,default=8192)
    p.add_argument("--block",type=int,default=8);p.add_argument("--dim",type=int,default=192)
    p.add_argument("--layers",type=int,default=2);p.add_argument("--prefix-decay",type=float,default=.7)
    p.add_argument("--train-steps",type=int,default=1000);p.add_argument("--finetune-steps",type=int,default=1000)
    p.add_argument("--calibration-steps",type=int,default=300)
    p.add_argument("--batch-size",type=int,default=32);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--seed",type=int,default=2021);p.add_argument("--min-validation-examples",type=int,default=1)
    p.add_argument("--spectral-block",type=int,default=8);p.add_argument("--spectral-rank",type=int,default=4)
    p.add_argument("--head-output-rank",type=int,default=0);p.add_argument("--spectral-bits",type=int,default=8)
    p.add_argument("--sparse-backend",choices=["auto","coo","csr"],default="auto")
    p.add_argument("--profile-widths",nargs="+",type=int,default=[2,3,4,5,6,7,8,9,16,32,64,128])
    p.add_argument("--profile-contexts",nargs="+",type=int,default=[64,512,2048])
    p.add_argument("--profile-repeats",type=int,default=2)
    p.add_argument("--min-gain",type=float,default=1.05);p.add_argument("--query-interval",type=int,default=8)
    p.add_argument("--explore-neural",type=int,default=0)
    p.add_argument("--explore-retrieval",type=int,default=0)
    p.add_argument("--last-logits",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--snapshot-mode",choices=["auto","full"],default="auto")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--profile-only",action="store_true");mode.add_argument("--train-only",action="store_true")
    mode.add_argument("--reuse-checkpoint",action="store_true")
    p.add_argument("--overwrite-checkpoint",action="store_true")
    p.add_argument("--checkpoint",default="logs/v24-latent.pt")
    p.add_argument("--output",default="logs/v24.json")
    return p


def check_args(p,a):
    import math
    from experiments.qwen.qwen_v234_sparse import index_storage_bytes
    try:
        SpectralConfig(a.spectral_block,a.spectral_rank,a.head_output_rank,a.spectral_bits)
        index_storage_bytes(a.spectral_block)
        if (min(a.tokens,a.limit,a.repeats,a.teacher_tokens,a.teacher_stride,a.teacher_topk,
                a.shortlist,a.block,a.dim,a.layers,a.train_steps,a.finetune_steps,a.calibration_steps,
                a.batch_size,a.min_validation_examples,a.profile_repeats,a.query_interval)<1
                or a.width<2 or a.width>256 or a.dim<8 or a.shortlist<2 or a.gpu<0 or a.seed<0
                or a.teacher_max_new<=a.block or min(a.profile_widths)<2
                or min(a.profile_contexts)<4 or min(a.explore_neural,a.explore_retrieval)<0
                or not all(math.isfinite(x) for x in (a.temperature,a.kd_weight,a.lr,a.prefix_decay,a.min_gain))
                or a.temperature<=0 or not 0<=a.kd_weight<=1 or not 0<a.prefix_decay<=1
                or a.lr<=0 or a.min_gain<1):
            raise ValueError("invalid V24 dimensions, budgets, or controller options")
        if not any(w<=a.width for w in a.profile_widths):
            raise ValueError("profile must include at least one width <= --width")
    except ValueError as exc:p.error(str(exc))


def run_profile(model,tok,device,snapshotter,a):
    import torch
    sync=lambda:torch.cuda.synchronize(device)
    forward=TargetForward(model,device,True,a.last_logits)
    # Profile-only material must never be from independent benchmark questions.
    text="A calibrated timing run records sequential numeric operations. The measurement checks cached state consistency. "
    seed=tok(text,add_special_tokens=False).input_ids
    contexts=[]
    with torch.inference_mode():
        for length in sorted(set(a.profile_contexts)):
            tokens=(seed*((length+len(seed)-1)//len(seed)))[:length]
            cache,pred,_=forward(tokens,None,False)
            contexts.append((length,cache,pred[-1]))
        # Validate optional last-logit truncation against ordinary full-logit
        # single-token and multi-token forwards, including continuation.
        if forward.last_logits:
            ordinary=TargetForward(model,device,True,False)
            for _,cache,nxt in contexts:
                x,_=snapshotter.clone(cache);y,_=snapshotter.clone(cache)
                for _ in range(3):
                    x,p,_=forward([nxt],x,False);y,q,_=ordinary([nxt],y,False)
                    if p!=q:
                        forward=ordinary;break
                    nxt=p[-1]
                if not forward.last_logits:break
            if not forward.last_logits:
                contexts=[]
                for length in sorted(set(a.profile_contexts)):
                    tokens=(seed*((length+len(seed)-1)//len(seed)))[:length]
                    cache,pred,_=forward(tokens,None,False)
                    contexts.append((length,cache,pred[-1]))
        a.last_logits=forward.last_logits
        start=time.monotonic()
        def emit(i,n,r):
            if i==1 or i%20==0 or i==n:
                print(f"Profile {i}/{n} width={r['width']} mode={r['mode']} prefix={r['accepted']} "
                      f"exact={r['exact']} ETA={(time.monotonic()-start)*(n-i)/i:.0f}s",flush=True)
        report=profile(forward,snapshotter.clone,contexts,sorted({w for w in a.profile_widths if w<=a.width}),
                       a.profile_repeats,sync,emit)
    report.update(last_logits=a.last_logits,seconds=time.monotonic()-start,snapshot_reason=snapshotter.reason,
                  gpu_name=torch.cuda.get_device_name(device),dtype=a.dtype,model=a.model,
                  torch_version=torch.__version__,cuda_version=torch.version.cuda)
    return report


def main():
    p=parser();a=p.parse_args();check_args(p,a)
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from experiments.qwen.run_qwen_v15 import Drafter,PROMPTS
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v17 import suite as standard_suite
    from experiments.qwen.run_qwen_v18 import decode as classic_decode
    device=torch.device("cuda",a.gpu)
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
    if a.profile_only or a.train_only or not a.reuse_checkpoint:
        report=run_profile(model,tok,device,snap,a)
        profile_path=Path(a.output) if a.profile_only else Path(a.checkpoint).with_suffix(".profile.json")
        atomic_json(profile_path,report)
        print(f"Profile written: {profile_path}; disabled={report['disabled']}",flush=True)
        if a.profile_only:return
    if a.reuse_checkpoint:
        payload,nets=load(model,device,a)
        report=run_profile(model,tok,device,snap,a)
    else:
        payload,nets=train(model,tok,device,eos,a,encode)
    if a.train_only:
        print("V24 training and calibration complete",flush=True);return
    # Profile actual worker GPU; no cross-device timing assumptions.
    profile_path=Path(a.output).with_suffix(".profile.json")
    atomic_json(profile_path,report)
    table=CostTable(report)
    print(f"Enabled widths={table.widths} disabled={table.disabled}",flush=True)
    vocab=payload["vocab"]
    probe=dict(h=payload["proposal_probe_h"],a=payload["proposal_probe_a"])
    runtime_costs={key:proposal_latency(net,probe,device) for key,net in nets.items()}
    print(f"Worker proposal timings: {json.dumps(runtime_costs)}",flush=True)
    retrieval=Drafter()
    for prompt,generated in payload["train_sequences"]:retrieval.observe(prompt+generated)
    legacy=a.suite=="legacy"
    if legacy:eos=set()
    tasks=([("legacy",q,None) for q in PROMPTS] if legacy else cases() if a.suite=="fast" else
           confirmation_cases() if a.suite=="confirmation" else standard_suite(a.suite))[:a.limit]
    methods=list(dict.fromkeys(a.methods))
    if "v24_greedy" not in methods:methods.insert(0,"v24_greedy")
    expected=len(tasks)*a.repeats
    if not expected:raise ValueError("empty evaluation")
    # Confirmation defaults to no exploratory probes. The evaluation policy
    # and principal method are fixed before confirmation is run.
    if a.suite=="confirmation":
        a.explore_neural=0;a.explore_retrieval=0
    metadata=dict(gpu_name=torch.cuda.get_device_name(device),torch_version=torch.__version__,
        cuda_version=torch.version.cuda,transformers_version=transformers.__version__,
        model_revision=getattr(model.config,"_commit_hash",None),snapshot_reason=snap.reason,
        architecture=payload["architecture"],training_config=payload["training_config"],
        heldout=payload["validation"],runtime_proposal_latency=runtime_costs,profile=str(profile_path),profile_disabled=table.disabled,
        profile_seconds=report["seconds"],last_logits=a.last_logits,
        primary_confirmation_method="v24_sparse",confirmation_prompts_sha256=__import__("hashlib").sha256(
            json.dumps(confirmation_cases()).encode()).hexdigest())
    rows=[];started=time.monotonic()
    def run(name,ids,n):
        if name=="baseline":return classic_decode(model,ids,n,eos,None,a.width,"baseline")
        if name=="v19":return decode_v19(model,ids,n,eos,retrieval,GateConfig(width=a.width))
        if name=="v20":return decode_v20(model,ids,n,eos,retrieval,Config(width=a.width),snap)
        greedy=name=="v24_greedy"
        key={"v24_full":"sparse","v24_sparse":"sparse","v24_dense":"dense","v24_hard":"hard"}.get(name)
        net=nets[key] if key else None
        cost=runtime_costs[key]["p90_ms"]/1000 if key else 0.
        return decode(model,ids,n,eos,retrieval,net,vocab,payload["retrieval"],a,table,snap,
                      full_only=name=="v24_full",greedy_only=greedy,neural_cost=cost)
    for i,(category,q,answer) in enumerate(tasks):
        ids=encode(q,not legacy,a.suite=="fast")
        for rep in range(a.repeats):
            order=["baseline"]+methods
            shift=(i+rep)%len(order);order=order[shift:]+order[:shift]
            if not rows:
                for name in order:run(name,ids,min(8,a.tokens))
            row=dict(question=q,category=category,answer=answer,repeat=rep,order=order)
            if a.suite=="confirmation":row["confirmation_topic"]=CONFIRMATION_TOPICS[i//len(CONFIRMATION_TEMPLATES)]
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
            atomic_json(a.output,dict(config=vars(a),environment=metadata,summary=summary,rows=rows))
            scores=" ".join(f"{n}={summary[n]['speedup']:.3f}x exact={row[n+'_exact']}" for n in methods)
            print(f"{a.suite} {len(rows)}/{expected} {scores} ETA={(time.monotonic()-started)*(expected-len(rows))/len(rows):.0f}s",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if any(not v["all_exact"] or v["regressions"] for v in summary.values()):raise SystemExit(2)


if __name__=="__main__":main()
