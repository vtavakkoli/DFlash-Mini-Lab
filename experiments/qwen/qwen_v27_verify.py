"""V27: width-specific target routing, numerical diagnostics, guarded replay.

A screened block path is empirically checked, NOT a proof of bit-exactness.
Strict mode uses the original sequential model for every committed token.
"""
import contextlib
import math
import statistics
import time
from collections import Counter
from experiments.qwen.qwen_v25_verify import Dispatch
from experiments.qwen.qwen_v24_verify import percentile,monotone_survival,prefix_distribution

CALIBRATION=(
    "A librarian examines a damaged index and explains a practical repair. ",
    "Discuss the way a garden changes as the seasons pass. ",
    "A student records measurements during an experiment with a pendulum. ",
    "Explain the relationship between a bicycle chain and its gears. ",
)

def replay_plan(costs,n):
    """Minimum measured-cost composition over all admitted widths."""
    if n<0 or 1 not in costs or not all(k>=1 and math.isfinite(v) and v>0 for k,v in costs.items()):
        raise ValueError("invalid replay costs")
    dp=[(0.,[])]+[(math.inf,[]) for _ in range(n)]
    for i in range(1,n+1):
        for w,c in sorted(costs.items(),reverse=True):
            if w<=i and dp[i-w][0]+c<dp[i][0]:
                dp[i]=(dp[i-w][0]+c,dp[i-w][1]+[w])
    return dp[n]

def select_widths(rows,widths,margin_factor=2.,greedy_cost=0.):
    selected={}
    for w in widths:
        candidates=[]
        for backend in ("original","triton"):
            group=[r for r in rows if r["width"]==w and r["backend"]==backend]
            if group and all(r["exact"] and r.get("seconds") is not None and
                (backend!="triton" or r.get("hits",0)>0) for r in group):
                err=max(r["max_logit_error"] for r in group)
                pass_rate=sum(r.get("min_candidate_margin") is not None and r["min_candidate_margin"]>2*margin_factor*err for r in group)/len(group)
                candidates.append(dict(backend=backend,seconds=max(r["seconds"] for r in group),
                    max_logit_error=err,empirical_guard_pass_rate=pass_rate))
        if candidates:
            selected[w]=min(candidates,key=lambda x:x["seconds"]+(1-x["empirical_guard_pass_rate"])*w*greedy_cost)
    return selected

class Router:
    def __init__(self,model,device,snapshot,report,dispatch=None,margin_factor=2.,strict=False):
        self.model,self.device,self.snapshot=model,device,snapshot
        self.selected={int(k):v for k,v in report["selected"].items()}
        self.dispatch=dispatch;self.margin_factor=margin_factor;self.strict=strict
        self.greedy_cost=report["greedy_p90_seconds"];self.clone_cost=report["clone_p90_seconds"]
        self.costs={1:self.greedy_cost,**{w:x["seconds"]+self.clone_cost+
            (1-x.get("empirical_guard_pass_rate",1.))*w*self.greedy_cost for w,x in self.selected.items()}}
        self.routes=Counter()
        self.plans={k:replay_plan(self.costs,k) for k in range(1,max([1,*self.selected])+1)}
    def invoke(self,tokens,cache,backend="original",margins=False,hidden=True):
        import torch
        ctx=self.dispatch.enabled([len(tokens)]) if backend=="triton" and self.dispatch else contextlib.nullcontext()
        with ctx:
            state=self.model(input_ids=torch.tensor([tokens],device=self.device),
                past_key_values=cache,use_cache=True,output_hidden_states=hidden)
        logits=state.logits[0];ids=logits.argmax(-1).tolist()
        h=state.hidden_states[-1][0,-1].detach().float().unsqueeze(0) if hidden else None
        gap=None
        if margins:
            top=logits.float().topk(2,dim=-1).values
            gap=(top[:,0]-top[:,1]).tolist()
        return state.past_key_values,ids,h,gap
    def original(self,tokens,cache):
        cache,p,h,_=self.invoke(tokens,cache,"original")
        return cache,p,h
    def single(self,token,cache):
        self.routes["original_t1"]+=1
        return self.original([token],cache)
    def block(self,tokens,cache):
        w=len(tokens);route=self.selected[w]
        self.routes[f'{route["backend"]}_w{w}']+=1
        before=self.dispatch.hits if self.dispatch else 0
        result=self.invoke(tokens,cache,route["backend"],True)
        if route["backend"]=="triton":
            hits=(self.dispatch.hits if self.dispatch else 0)-before
            self.routes["triton_actual_layer_calls"]+=hits
            if not hits:raise ValueError("calibrated Triton route had no runtime hook hits")
        return result
    def guarded(self,width,gaps,positions=None):
        # This is an empirical margin heuristic, not a certified error bound.
        x=self.selected[width]
        threshold=2*self.margin_factor*x["max_logit_error"]
        check=gaps if positions is None else gaps[:positions]
        return bool(check) and all(math.isfinite(g) and g>threshold for g in check)
    def replay(self,cache,tokens):
        """Read only known proposed prefix. Work on an isolated cache for
        multi-token chunks; low margins fall back to original T=1 calls."""
        calls=0;fallback=0;h=None;p=None;consistent=True
        plan=self.plans.get(len(tokens),(0.,[1]*len(tokens)))[1]
        offset=0
        for w in plan:
            part=tokens[offset:offset+w];offset+=w
            self.routes[f"replay_width_{w}"]+=1
            if p is not None and p[-1]!=part[0]:consistent=False;break
            if w==1 or self.strict:
                for t in part:
                    cache,p,h=self.single(t,cache);calls+=1
                continue
            trial,_=self.snapshot.clone(cache)
            trial,pred,h,gaps=self.block(part,trial);calls+=1
            if self.guarded(w,gaps) and pred[:-1]==part[1:]:
                cache,p=trial,pred
            else:
                del trial;fallback+=1;p=None
                for t in part:
                    if p is not None and p[-1]!=t:consistent=False;break
                    cache,p,h=self.single(t,cache);calls+=1
                if not consistent:break
        return cache,p[-1] if p is not None else None,h,calls,fallback,consistent
    def estimate(self,width,accepted):
        if width not in self.selected:return math.inf
        good=accepted+1
        full=self.clone_cost+self.selected[width]["seconds"]
        full+=(1-self.selected[width].get("empirical_guard_pass_rate",1.))*good*self.greedy_cost
        if good==width:return full
        # Both replay isolation and per-segment guards incur clone costs.
        plan=self.plans[good]
        return full+self.clone_cost+plan[0]

def sequential_round(router,cache,block):
    """Accept only original sequential argmax decisions; never use future IDs."""
    good=0;p=None;h=None
    for i,tok in enumerate(block):
        if i and p[-1]!=tok:break
        cache,p,h=router.single(tok,cache);good+=1
    return cache,good,p[-1],h,dict(calls=good,replay_tokens=0,guard_fallbacks=0,
        sequential_rounds=1,guarded_rounds=0,guarded_accepted=0,snapshot_seconds=0.,verification_seconds=0.,replay_seconds=0.)

def verify_round(router,cache,block):
    if not block:raise ValueError("empty block")
    if len(block)==1 or router.strict or len(block) not in router.selected:
        return sequential_round(router,cache,block)
    w=len(block);t=time.perf_counter();trial,_=router.snapshot.clone(cache)
    snapshot_seconds=time.perf_counter()-t;t=time.perf_counter()
    try:
        trial,p,h,gaps=router.block(block,trial)
    except (RuntimeError,ValueError) as exc:
        del trial
        router.routes[f"backend_failure_w{w}"]+=1
        print(f"V27 block fallback width={w}: {type(exc).__name__}: {str(exc)[:160]}",flush=True)
        cache,good,nxt,h,stats=sequential_round(router,cache,block)
        stats["calls"]+=1;stats["guard_fallbacks"]+=1;stats["snapshot_seconds"]+=snapshot_seconds
        stats["verification_seconds"]+=time.perf_counter()-t;stats["backend_failures"]=1
        return cache,good,nxt,h,stats
    verification_seconds=time.perf_counter()-t
    good=1
    for guess,pred in zip(block[1:],p[:-1]):
        if guess!=pred:break
        good+=1
    stats=dict(calls=1,replay_tokens=0,guard_fallbacks=0,sequential_rounds=0,guarded_rounds=1,guarded_accepted=0,
        snapshot_seconds=snapshot_seconds,verification_seconds=verification_seconds,replay_seconds=0.)
    # Include the boundary logit: it drives next round's anchor.
    if router.guarded(w,gaps,good):
        if good==w:
            stats["guarded_accepted"]=good-1
            return trial,good,p[-1],h,stats
        del trial
        t=time.perf_counter();base,_=router.snapshot.clone(cache)
        try:
            committed,nxt,h,calls,fallback,consistent=router.replay(base,block[:good])
            stats.update(calls=1+calls,replay_tokens=good,guard_fallbacks=fallback,
                         replay_seconds=time.perf_counter()-t)
            if consistent and nxt==p[good-1]:
                stats["guarded_accepted"]=good-1
                return committed,good,nxt,h,stats
            del committed
        except (ValueError,RuntimeError) as exc:
            router.routes[f"replay_failure_w{good}"]+=1
            print(f"V27 replay fallback width={good}: {type(exc).__name__}: {str(exc)[:160]}",flush=True)
            stats["backend_failures"]=1;stats["replay_seconds"]=time.perf_counter()-t
        del base
    else:
        del trial
    # A suspected numerical disagreement discards every trial state. Recheck
    # the complete proposed block sequentially starting from the untouched cache.
    t=time.perf_counter();cache,good,nxt,h,m=sequential_round(router,cache,block)
    stats["calls"]+=m["calls"];stats["guard_fallbacks"]+=1
    stats["sequential_rounds"]+=1;stats["replay_tokens"]+=good
    stats["replay_seconds"]+=time.perf_counter()-t
    return cache,good,nxt,h,stats

def continuation_mismatch(single, cache, token, truth, width, steps=2):
    """Check the next tokens after a verified block consumes truth[:width].

    The next input is truth[width], so its prediction is truth[width+1].
    """
    if len(truth)<=width+steps or token!=truth[width]:
        raise ValueError("invalid continuation reference")
    for j in range(steps):
        cache,p,_=single(token,cache)
        token=p[-1]
        expected=truth[width+j+1]
        if token!=expected:
            return dict(offset=width+j,expected=expected,actual=token,stage="continuation")
    return None

def profile(model,tok,device,snapshot,args,encode,emit=None):
    """Numerical BF16 block vs cached sequential probes at EVERY width 2..H+1.
    Calibration rows include full logits error, margins, first differing ID,
    a corrupted proposal probe, and continuation after cache commit."""
    import torch
    sync=lambda:torch.cuda.synchronize(device)
    widths=list(range(2,args.horizon+2))
    dispatch=Dispatch(model,"triton")
    router=Router(model,device,snapshot,dict(selected={},greedy_p90_seconds=1.,clone_p90_seconds=1.),dispatch)
    rows=[];singles=[];clones=[]
    n=args.calibration_prompts
    texts=CALIBRATION[:n]
    with torch.inference_mode():
        for context in args.profile_contexts:
            for index,text in enumerate(texts):
                # Full authored/chat input followed by a generated offset;
                # no evaluation prompt and no future evaluation tokens.
                raw=encode(text*(1+context//max(1,len(tok(text,add_special_tokens=False).input_ids))),True)
                ids=raw[0,:context].tolist()
                base,p,_=router.original(ids,None);truth=[p[-1]]
                for _ in range(args.calibration_offset):
                    base,p,_=router.single(truth[-1],base);truth=[p[-1]]
                sync();t=time.perf_counter();ref,_=snapshot.clone(base);sync()
                clones.append(max(time.perf_counter()-t,1e-9))
                logits=[]
                for _ in range(max(widths)+2):
                    sync();t=time.perf_counter()
                    state=model(input_ids=torch.tensor([[truth[-1]]],device=device),past_key_values=ref,
                        use_cache=True,output_hidden_states=True)
                    x=state.logits[0,-1].float();truth.append(int(x.argmax()));sync()
                    singles.append(time.perf_counter()-t);logits.append(x.cpu());ref=state.past_key_values
                del ref,state,x
                reference=torch.stack(logits).to(device)
                for w in widths:
                    block=truth[:w]
                    for backend in ("original","triton"):
                        if backend=="triton" and (w>32 or not dispatch.sites or args.verify_backend=="original"):continue
                        exact=True;error=None;diff=0.;gap=None;first=None;times=[];before=dispatch.hits
                        try:
                            ctx=lambda:dispatch.enabled([w]) if backend=="triton" else contextlib.nullcontext()
                            for rep in range(args.profile_repeats+1):
                                trial,_=snapshot.clone(base);sync();t=time.perf_counter()
                                with ctx():
                                    state=model(input_ids=torch.tensor([block],device=device),past_key_values=trial,
                                        use_cache=True,output_hidden_states=True)
                                result=state.logits[0].float()
                                pred=result.argmax(-1).tolist()
                                top=result.topk(2,dim=-1).values;gaps=(top[:,0]-top[:,1])
                                sync()
                                if rep:times.append(time.perf_counter()-t)
                                err=float((result-reference[:w]).abs().max())
                                diff=max(diff,err) if math.isfinite(err) else math.inf
                                g=float(gaps.min());gap=g if gap is None else min(gap,g)
                                ok=pred==truth[1:w+1]
                                if not ok and first is None:
                                    j=next(j for j,(u,v) in enumerate(zip(pred,truth[1:w+1])) if u!=v)
                                    rt=reference[j].topk(2).values
                                    first=dict(offset=j,expected=truth[j+1],actual=pred[j],
                                               reference_margin=float(rt[0]-rt[1]),candidate_margin=float(gaps[j]))
                                exact=exact and ok and math.isfinite(err) and math.isfinite(g)
                                trial=state.past_key_values
                                if ok:
                                    mismatch=continuation_mismatch(router.single,trial,pred[-1],truth,w)
                                    if mismatch is not None and first is None:first=mismatch
                                    exact=exact and mismatch is None
                                del state,result,trial
                            # Reject a wrong future token at a changing offset,
                            # checking only logits before that input becomes visible.
                            wrong=block[:];j=max(1,w//2);wrong[j]=0 if wrong[j]!=0 else 1
                            with ctx():
                                _,p,_,_=router.invoke(wrong,snapshot.clone(base)[0],"original",False)
                            if p[:j]!=truth[1:j+1] and first is None:first=dict(stage="rejected_suffix_prefix",expected=truth[1:j+1],actual=p[:j])
                            exact=exact and p[:j]==truth[1:j+1]
                        except Exception as exc:
                            exact=False;error=f"{type(exc).__name__}: {str(exc)[:240]}"
                            if "out of memory" in str(exc).lower():torch.cuda.empty_cache()
                        rows.append(dict(context=len(ids)+args.calibration_offset,calibration=index,width=w,backend=backend,
                            exact=exact,seconds=percentile(times) if times else None,max_logit_error=diff if math.isfinite(diff) else None,
                            min_candidate_margin=gap if gap is not None and math.isfinite(gap) else None,
                            first_mismatch=first,hits=dispatch.hits-before,error=error))
                    if w==2 or w%4==0 or w==widths[-1]:
                        print(f"V27 profile context={context} prompt={index+1}/{n} width={w}/{widths[-1]}",flush=True)
                del reference,base
                if emit:emit(dict(rows=rows,complete=False))
    selected=select_widths(rows,widths,args.margin_factor,percentile(singles))
    report=dict(rows=rows,selected=selected,greedy_p90_seconds=percentile(singles),clone_p90_seconds=percentile(clones),
                complete=True,margin_factor=args.margin_factor,
                note="Width admission and logit error are empirical. Strict original sequential mode is the correctness control.")
    return report,dispatch

def choose(router,probabilities,proposal_costs,greedy_cost,gate_cost,min_gain,cap):
    """Expected saved wall time, including prefix rejection/replay."""
    p=monotone_survival(probabilities);best=None
    for k,c in proposal_costs.items():
        w=k+1
        if k>min(cap,len(p)) or w not in router.selected:continue
        probs=prefix_distribution(p[:k]);expected=1+sum(p[:k])
        cost=c+gate_cost+sum(q*router.estimate(w,j) for j,q in enumerate(probs))
        saved=expected*greedy_cost-cost
        if cost>0 and expected*greedy_cost>=min_gain*cost and (best is None or saved>best["saved"]):
            best=dict(horizon=k,saved=saved,expected=expected,seconds=cost,gain=expected*greedy_cost/cost)
    return best
