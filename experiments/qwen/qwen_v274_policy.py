"""Budgeted, calibration-only recovery scheduling and precision evidence."""
import math
import statistics
import time
from collections import Counter
from experiments.qwen.qwen_v26_scale_oracle import lookup
from experiments.qwen.qwen_v273_ablation import PHASES,COUNTS

def survival_from_counts(trials,hits):
    """Smoothed monotone survival at accepted anchor offsets; S(0)=1."""
    if len(trials)!=len(hits) or not trials:raise ValueError("invalid calibration counts")
    out=[1.]
    for n,k in zip(trials[1:],hits[1:]):
        if not 0<=k<=n:raise ValueError("invalid survival count")
        # No observations: use conservative zero, not an optimistic extrapolation.
        out.append(min(out[-1],(k+1)/(n+2) if n else 0.))
    return out

def estimate_survival(forward,encode,eos,texts,max_width=32,tokens=96):
    """Greedy references only on disjoint calibration text, never held-out prompts."""
    trials=[0]*max_width;hits=[0]*max_width
    for text in texts:
        prompt=encode(text)[0].tolist()
        cache,p,_=forward(prompt,None,False);truth=[]
        for _ in range(tokens):
            anchor=p[-1];truth.append(anchor)
            if anchor in eos:break
            cache,p,_=forward([anchor],cache,False)
        for i,anchor in enumerate(truth):
            if anchor in eos:break
            guessed=lookup(prompt+truth[:i+1],min(max_width-1,len(truth)-i-1),4)
            match=True;trials[0]+=1;hits[0]+=1
            for j,g in enumerate(guessed,1):
                if j>=max_width or i+j>=len(truth):break
                trials[j]+=1;match=match and g==truth[i+j];hits[j]+=int(match)
    return dict(trials=trials,hits=hits,survival=survival_from_counts(trials,hits),
                calibration_prompts=len(texts),token_limit=tokens)

def optimal_plan(length,costs,record_bytes,budget,survival):
    """Minimize E[verification seconds] of a fixed proposal under peak record bound.

    At offset i the first token of that chunk is known to match. Reach i+w
    with conditional probability S(i+w)/S(i). Future cost is zero at the end.
    Width 1 denotes ordinary target execution (no checkpoint record).
    """
    if length<1 or length>len(survival) or budget<0:raise ValueError("invalid planning geometry")
    if len(survival)<length or survival[0]!=1 or any(not 0<=p<=1 for p in survival) or any(x<y for x,y in zip(survival,survival[1:])):raise ValueError("invalid survival")
    widths=sorted(w for w,c in costs.items() if isinstance(w,int) and w>0
                  and math.isfinite(c) and c>0 and w in record_bytes and 0<=record_bytes[w]<=budget)
    if 1 not in widths:raise ValueError("missing ordinary width-one fallback")
    dp=[0.]*(length+1);next_width=[0]*length
    for i in range(length-1,-1,-1):
        choices=[]
        for w in widths:
            j=i+w
            if j>length:continue
            q=(survival[j]/survival[i]) if j<length and survival[i]>0 else 0.
            choices.append((costs[w]+q*dp[j],record_bytes[w],w))
        v,_,w=min(choices);dp[i]=v;next_width[i]=w
    plan=[];i=0
    while i<length:
        w=next_width[i];plan.append(w);i+=w
    return dict(widths=plan,expected_seconds=dp[0],peak_record_bytes=max(record_bytes[w] for w in plan))

def build_plans(report,allowed,cap,budget,calibration):
    costs={};bytes_={1:0}
    g=[x.get("median_seconds") for x in report.get("greedy",[]) if x.get("median_seconds",0)>0]
    if not g:return {}
    costs[1]=statistics.median(g)
    for w in sorted(set(allowed)):
        rows=[r for r in report.get("checkpoint_rows",[]) if r.get("width")==w and r.get("exact") and r.get("median_seconds",0)>0]
        size=[r.get("phases",{}).get("checkpoint_bytes") for r in rows]
        if rows and size and all(isinstance(s,(int,float)) and s>0 for s in size):
            costs[w]=statistics.median(r["median_seconds"] for r in rows)
            bytes_[w]=int(max(size))
    return {w:optimal_plan(w,costs,bytes_,budget,calibration["survival"]) for w in range(1,cap+1)}

def scheduled_round(cache,block,forward,checkpoint,plan,sync):
    """Execute precommitted plan, checking every inter-chunk boundary."""
    if sum(plan)!=len(block) or any(w<1 for w in plan):raise ValueError("invalid chunk schedule")
    pos=0;nxt=None;h=None;m=Counter();peak=0;chunks=0;written=0;read=0
    for w in plan:
        if pos and block[pos]!=nxt:break
        if w==1:
            t=time.perf_counter();cache,p,h=forward([block[pos]],cache,False);sync()
            good=1;nxt=p[-1];delta=dict(calls=1,verify_seconds=time.perf_counter()-t)
        else:
            cache,good,nxt,h,delta=checkpoint(cache,block[pos:pos+w],sync);chunks+=1
        if not 1<=good<=w:raise RuntimeError("invalid accepted chunk width")
        m.update({k:delta.get(k,0) for k in PHASES+COUNTS})
        size=delta.get("checkpoint_bytes",0);peak=max(peak,size)
        written+=size
        if delta.get("checkpoint_commits"):read+=size//w
        pos+=good
        if good<w:break
    return cache,pos,nxt,h,dict(m,checkpoint_bytes=peak,chunk_calls=chunks,
        record_write_bytes=written,record_restore_read_bytes=read)

def diagnose(report):
    """Evidence about numerical failures, not an automatic causal diagnosis."""
    groups={}
    for section in ("rows","checkpoint_rows"):
        for r in report.get(section,[]):
            key=f"{section}:{r.get('backend',r.get('mode','unknown'))}:w{r.get('width')}"
            g=groups.setdefault(key,dict(tests=0,passed=0,reasons=Counter(),positions=0,argmax_mismatches=0,
                uncertified_margin_positions=0,max_abs_error=None,hidden_max_abs_error=None,boundary_mismatches=0))
            g["tests"]+=1;g["passed"]+=int(bool(r.get("exact")))
            if not r.get("exact"):g["reasons"][r.get("reason") or r.get("error") or "logit/token/contract check failed"]+=1
            n=r.get("numerical") or {};errors=n.get("position_max_abs_error") or [];gaps=n.get("reference_gaps") or []
            g["positions"]+=len(errors);g["argmax_mismatches"]+=len(n.get("argmax_mismatch_positions") or [])
            g["uncertified_margin_positions"]+=sum(2*e>=z for e,z in zip(errors,gaps))
            for field,value in (("max_abs_error",n.get("max_abs_error")),("hidden_max_abs_error",r.get("hidden_max_abs_error"))):
                if isinstance(value,(int,float)) and math.isfinite(value):
                    g[field]=max(g[field] or 0,value)
            g["boundary_mismatches"]+=int(r.get("boundary_match") is False)
    return dict(complete=bool(report.get("complete")),full_widths=sorted(int(w) for w in report.get("selected",{})),
        checkpoint_widths=report.get("checkpoint_widths",[]),checkpoint_reason=report.get("checkpoint_reason"),
        groups=groups,note="2*Linf < reference gap is sufficient for argmax on that measured position only. Other failures may be cache or kernel-contract issues; no universal guarantee.")
