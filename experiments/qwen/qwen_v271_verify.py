"""V27.1: V26-style transactions with per-route empirical numerical screening.

No global logit-margin veto. A route is admitted only after exact accepted
prefix, boundary and continuation tests on calibration prompts. This is
empirical, not a proof of bit-identical decoding outside those prompts.
Unadmitted routes and runtime failures use original T=1 verification.
"""
import contextlib
import math
import statistics
import time
from collections import Counter, defaultdict
from experiments.qwen.qwen_v24_verify import outcome_points, percentile
from experiments.qwen.qwen_v25_verify import Dispatch
from experiments.qwen.qwen_v26_checkpoint import PrefixCheckpointer, profile_checkpoints, accepted_count
from experiments.qwen.qwen_v27_verify import CALIBRATION


def metrics():
    return dict(calls=0,snapshot_seconds=0.,verify_seconds=0.,replay_seconds=0.,
                replays=0,replay_tokens=0,boundary_rejections=0,committed_chunks=0,
                full_blocks=0,checkpoint_commits=0,replay_tokens_avoided=0,
                checkpoint_bytes=0,checkpoint_seconds=0.,backend_failures=0,
                numerical_mismatches=0,screened_commits=0)


def sequential(cache,block,forward,clock=time.perf_counter):
    """Stop *before* feeding a wrong proposed token to the committed cache."""
    if not block:raise ValueError("empty block")
    m=metrics();t=clock();p=None;h=None;good=0
    for token in block:
        if p is not None and p[-1]!=token:break
        cache,p,h=forward([token],cache,False)
        if len(p)!=1:raise RuntimeError("invalid single-token output")
        good+=1;m["calls"]+=1
    m["verify_seconds"]=clock()-t
    m["committed_chunks"]=good
    return cache,good,p[-1],h,m


def full_round(cache,block,forward,snapshot,block_forward,clock=time.perf_counter):
    """The V26 whole-block commit; rejected trial is discarded, not cropped.

    An accepted partial prefix is replayed with authoritative T=1 decisions.
    This costs more than a successful prefix checkpoint but disallows an
    uncalibrated intermediate replay width. Trial failures leave cache intact.
    """
    if len(block)<2:return sequential(cache,block,forward,clock)
    m=metrics();t=clock()
    try:
        trial,_=snapshot(cache)
        m["snapshot_seconds"]=clock()-t;t=clock()
        m["calls"]+=1
        trial,p,h=block_forward(block,trial)
        m["verify_seconds"]=clock()-t
        good=accepted_count(block,p)
        if good==len(block):
            m["screened_commits"]=good-1;m["committed_chunks"]=1;m["full_blocks"]=1
            return trial,good,p[-1],h,m
        boundary=p[good-1]
        del trial
    except (ValueError,TypeError,AttributeError,RuntimeError) as exc:
        if "out of memory" in str(exc).lower():raise
        m["backend_failures"]=1;m["verify_seconds"]+=max(0.,clock()-t)
        good=boundary=None
    t=clock()
    cache,n,nxt,h,replay=sequential(cache,block,forward,clock)
    m["replays"]=1;m["replay_tokens"]=n;m["calls"]+=replay["calls"]
    m["committed_chunks"]=1;m["replay_seconds"]=clock()-t
    if good is not None and (n!=good or nxt!=boundary):m["numerical_mismatches"]=1
    return cache,n,nxt,h,m


def admission(rows,widths,contexts,seed_count):
    """Complete, exact sampled outcomes per context/seed/backend; never admit
    missing, failed, nonfinite or silently non-dispatched routes.
    The fastest worst-observed perfect-round route among passing backends wins.
    """
    selected={};merged=[]
    for w in widths:
        candidates=[]
        required={(c,s,k) for c in contexts for s in range(seed_count) for k in outcome_points(w)}
        for backend in ("original","triton"):
            group=[r for r in rows if r["width"]==w and r["backend"]==backend]
            keys={(r["context"],r["seed"],r["accepted"]) for r in group}
            if len(group)!=len(required) or keys!=required:continue
            if not all(r["exact"] and math.isfinite(r.get("p90_seconds") or math.inf)
                       and r["p90_seconds"]>0 and r.get("numerical",{}).get("finite")
                       and isinstance(r["numerical"].get("max_abs_error"),(int,float))
                       and math.isfinite(r["numerical"]["max_abs_error"]) and (backend!="triton" or r.get("hits",0)>0)
                       for r in group):continue
            candidates.append((max(r["p90_seconds"] for r in group if r["accepted"]==w-1),backend,group))
        if not candidates:continue
        seconds,backend,group=min(candidates,key=lambda x:(x[0],x[1]))
        selected[w]=dict(backend=backend,perfect_p90_seconds=seconds,
            calibration_rows=len(group),max_logit_error=max(r["numerical"]["max_abs_error"] for r in group))
        for c in contexts:
            for k in outcome_points(w):
                matches=[r for r in group if r["context"]==c and r["accepted"]==k]
                row=max(matches,key=lambda r:r["p90_seconds"])
                merged.append(dict(context=c,width=w,mode="full",accepted=k,exact=True,
                    median_seconds=row["median_seconds"],p90_seconds=row["p90_seconds"],samples=row["samples"]))
    return selected,merged


class Verifier:
    """Width-specific block dispatch and V26 recurrent checkpoint transactions."""
    def __init__(self,snapshot,dispatch,selected,checkpointer=None):
        self.snapshot=snapshot;self.dispatch=dispatch;self.selected={int(k):v for k,v in selected.items()}
        self.cp=checkpointer;self.disabled=set();self.routes=Counter()

    def block(self,forward,block,cache,backend):
        ctx=self.dispatch.enabled([len(block)]) if backend=="triton" else contextlib.nullcontext()
        before=self.dispatch.hits if self.dispatch else 0
        with ctx:result=forward(block,cache,True)
        if backend=="triton":
            hits=self.dispatch.hits-before
            self.routes["triton_layer_calls"]+=hits
            if hits<=0:raise RuntimeError("screened Triton route did not execute")
        return result

    def round(self,cache,block,forward,mode,clock=time.perf_counter,sync=lambda:None):
        w=len(block);key=(w,mode)
        if key in self.disabled or w<2:
            self.routes["sequential"]+=1
            return sequential(cache,block,forward,clock)
        if mode=="checkpoint" and self.cp is not None and w in self.cp.widths:
            before=self.cp.target_calls;t=clock()
            try:
                c,n,nxt,h,m=self.cp.round(cache,block,sync)
                m.update(screened_commits=n-1,backend_failures=0,numerical_mismatches=0)
                self.routes[f"checkpoint_w{w}"]+=1
                return c,n,nxt,h,m
            except (ValueError,TypeError,AttributeError,RuntimeError) as exc:
                if "out of memory" in str(exc).lower():raise
                spent=clock()-t
                self.disabled.add(key)
                self.routes["checkpoint_failure"]+=1
                c,n,nxt,h,m=sequential(cache,block,forward,clock)
                m["calls"]+=self.cp.target_calls-before
                m["replay_seconds"]+=spent;m["backend_failures"]=1
                return c,n,nxt,h,m
        if mode!="full" or w not in self.selected:
            self.routes["unadmitted_sequential"]+=1
            return sequential(cache,block,forward,clock)
        backend=self.selected[w]["backend"]
        self.routes[f"{backend}_w{w}"]+=1
        c,n,nxt,h,m=full_round(cache,block,forward,self.snapshot.clone,
                             lambda b,t:self.block(forward,b,t,backend),clock)
        if m["backend_failures"] or m["numerical_mismatches"]:
            self.disabled.add(key);self.routes["full_route_disabled"]+=1
        return c,n,nxt,h,m


def numerical(logits,reference):
    """Position-resolved logit error and top-two gaps, not a universal bound.
    Only positions causally preceding the injected wrong token are compared.
    """
    import torch
    a=logits.float();b=reference.float()
    delta=(a-b).abs();ag=a.topk(2,-1).values;bg=b.topk(2,-1).values
    ae=a.argmax(-1);be=b.argmax(-1);finite=bool(torch.isfinite(delta).all())
    errs=delta.amax(-1).tolist();candidate=(ag[:,0]-ag[:,1]).tolist()
    ref=(bg[:,0]-bg[:,1]).tolist()
    mismatches=[i for i,(x,y) in enumerate(zip(ae.tolist(),be.tolist())) if x!=y]
    return dict(finite=finite,max_abs_error=max(errs) if finite else None,
                rmse=float(delta.square().mean().sqrt()) if finite else None,
                position_max_abs_error=errs if finite else None,
                candidate_gaps=candidate if finite else None,reference_gaps=ref if finite else None,
                argmax_mismatch_positions=mismatches,
                reference_ties=sum(g==0. for g in ref),candidate_ties=sum(g==0. for g in candidate))


def profile(model,tok,device,snapshot,a,encode,emit=None):
    """Screen every chosen width/backend and sample rejection positions with
    independent T=1 references. Then reuse V26's exhaustive short-width
    checkpoint preflight (including hidden and continuation checks).
    """
    import torch
    from experiments.qwen.qwen_v24_decode import TargetForward
    from experiments.qwen.qwen_v25_kernels import triton
    sync=lambda:torch.cuda.synchronize(device)
    def clock():sync();return time.perf_counter()
    forward=TargetForward(model,device,True,False)
    dispatch=Dispatch(model,"triton")
    router=Verifier(snapshot,dispatch,{})
    widths=sorted(set(a.profile_widths));contexts=sorted(set(a.profile_contexts))
    seeds=CALIBRATION[:a.calibration_prompts]
    rows=[];greedy=[]
    def logits_forward(tokens,cache,backend):
        ctx=dispatch.enabled([len(tokens)]) if backend=="triton" else contextlib.nullcontext()
        before=dispatch.hits
        with ctx:
            s=model(input_ids=torch.tensor([tokens],device=device),past_key_values=cache,
                    use_cache=True,output_hidden_states=True)
        if backend=="triton" and dispatch.hits==before:raise RuntimeError("Triton hook not executed")
        return s.past_key_values,s.logits[0].detach().float()
    with torch.inference_mode():
        for context in contexts:
            for seed,text in enumerate(seeds):
                # Full chat-form prompts with a generated offset, matching V27.
                ids=encode(text*(1+context//max(1,len(tok(text,add_special_tokens=False).input_ids))),True)[0,:context].tolist()
                base,p,_=forward(ids,None,False)
                for _ in range(a.calibration_offset):base,p,_=forward([p[-1]],base,False)
                truth=[p[-1]];ref,_=snapshot.clone(base);refs=[];times=[]
                timing_cache,_=snapshot.clone(base);timing_token=truth[0]
                for _ in range(max(widths)+a.continuation_steps):
                    t=clock();timing_cache,timing_pred,_=forward([timing_token],timing_cache,False);times.append(clock()-t)
                    timing_token=timing_pred[-1]
                del timing_cache
                for _ in range(max(widths)+a.continuation_steps):
                    ref,x=logits_forward([truth[-1]],ref,"original")
                    truth.append(int(x[-1].argmax()));refs.append(x[-1].cpu())
                del ref,x
                reference=torch.stack(refs).to(device)
                greedy.append(dict(context=context,median_seconds=statistics.median(times),p90_seconds=percentile(times),samples=len(times)))
                for w in widths:
                    backends=["original"]+ (["triton"] if a.verify_backend=="auto" and triton is not None and dispatch.sites and w<=32 else [])
                    for backend in backends:
                        for k in outcome_points(w):
                            block=list(truth[:w])
                            if k<w-1:block[k+1]=1 if block[k+1]==0 else 0
                            before=dispatch.hits;exact=True;error=None;num={};ts=[];reason=None
                            try:
                                # Numerical probe also warms the width-specific kernel.
                                probe,_=snapshot.clone(base);probe,vals=logits_forward(block,probe,backend)
                                num=numerical(vals[:k+1],reference[:k+1])
                                exact=num["finite"] and not num["argmax_mismatch_positions"]
                                del probe,vals
                                for _ in range(a.profile_repeats):
                                    disposable,_=snapshot.clone(base)
                                    t=clock()
                                    c,n,nxt,h,m=full_round(disposable,block,forward,snapshot.clone,
                                        lambda b,s:router.block(forward,b,s,backend),clock)
                                    ts.append(clock()-t)
                                    ok=n==k+1 and nxt==truth[k+1] and not m["backend_failures"] and not m["numerical_mismatches"]
                                    if not ok:reason="accepted prefix or boundary mismatch"
                                    for j in range(a.continuation_steps):
                                        c,p,_=forward([nxt],c,False);nxt=p[-1]
                                        if nxt!=truth[k+j+2]:ok=False;reason="cache continuation mismatch"
                                        if not ok:break
                                    del c,h,disposable
                                    # The original cache must still be usable after the trial.
                                    untouched,_=snapshot.clone(base);_,p,_=forward([truth[0]],untouched,False);del untouched
                                    ok=ok and p[-1]==truth[1]
                                    exact=exact and ok
                            except Exception as exc:
                                if "out of memory" in str(exc).lower():raise
                                exact=False;error=f"{type(exc).__name__}: {str(exc)[:240]}"
                            rows.append(dict(context=context,seed=seed,width=w,backend=backend,accepted=k,
                                exact=bool(exact),error=error,reason=reason,numerical=num,hits=dispatch.hits-before,
                                median_seconds=statistics.median(ts) if ts else None,p90_seconds=percentile(ts) if ts else None,
                                samples=len(ts)))
                    print(f"V27.1 screen context={context} prompt={seed+1}/{len(seeds)} width={w} rows={len(rows)}",flush=True)
                    if emit:emit(dict(complete=False,rows=rows,greedy=greedy))
                del reference,base
        selected,rounds=admission(rows,widths,contexts,len(seeds))
        cp=PrefixCheckpointer(model,device,snapshot,a.checkpoint_budget_mb)
        ck=profile_checkpoints(model,tok,device,snapshot,a,cp,forward)
    report=dict(complete=True,rows=rows,selected=selected,greedy=greedy,rounds=rounds+ck,
        checkpoint_widths=sorted(cp.widths),checkpoint_rows=ck,checkpoint_reason=cp.reason,
        note="Empirical route screening only; no universal error bound or per-block global-margin veto. Independent raw-token audits required.")
    print("V27.1 admitted full widths:",sorted(selected),"checkpoint widths:",sorted(cp.widths),flush=True)
    return report,dispatch,cp
