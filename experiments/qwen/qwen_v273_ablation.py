"""Matched recovery controls; no learned drafter or oracle proposals.

Fixed maximum block width, common admitted widths and identical lookup history.
The chunked route bounds dense recurrent record size, not all GPU allocations.
"""
import hashlib
import json
import random
import time
from collections import Counter
from experiments.qwen.qwen_v26_scale_oracle import lookup

PHASES=("snapshot_seconds","verify_seconds","replay_seconds","checkpoint_seconds")
COUNTS=("calls","replays","replay_tokens","checkpoint_commits","replay_tokens_avoided",
        "backend_failures","numerical_mismatches","screened_commits")


def chunk_round(cache,block,forward,checkpoint,allowed,cap,sync):
    """Verify successive chunks; never feed a rejected boundary token."""
    pos=0;nxt=None;h=None;m=Counter();peak=0;chunks=0;written=0;read=0
    while pos<len(block):
        if pos and block[pos]!=nxt:break
        remaining=len(block)-pos
        w=max((w for w in allowed if w<=min(cap,remaining)),default=1)
        if w==1:
            t=time.perf_counter();cache,p,h=forward([block[pos]],cache,False);sync()
            good=1;nxt=p[-1];delta=dict(calls=1,verify_seconds=time.perf_counter()-t)
        else:
            cache,good,nxt,h,delta=checkpoint(cache,block[pos:pos+w],sync)
            chunks+=1
        if not 1<=good<=w:raise RuntimeError("invalid accepted chunk width")
        m.update({k:delta.get(k,0) for k in PHASES+COUNTS})
        size=delta.get("checkpoint_bytes",0);peak=max(peak,size)
        written+=delta.get("record_write_bytes",size)
        read+=delta.get("record_restore_read_bytes",size//w if delta.get("checkpoint_commits") else 0)
        pos+=good
        if good<w:break
    return cache,pos,nxt,h,dict(m,checkpoint_bytes=peak,chunk_calls=chunks,
        record_write_bytes=written,record_restore_read_bytes=read)


def decode(forward,prompt,n,eos,round_fn,allowed,cap,sync=lambda:None):
    """Return EOS-inclusive IDs and a trace digest independent of recovery."""
    if cap not in allowed:raise ValueError("fixed cap not admitted")
    history=list(prompt);out=[];trace=hashlib.sha256();phase=Counter();m=Counter()
    peak=0;sync();start=time.perf_counter();t=start
    cache,p,_=forward(history,None,False);sync();phase["prefill"]=time.perf_counter()-t
    anchor=p[-1];m["target_calls"]=1
    while len(out)<n:
        if anchor in eos or len(out)+1==n:out.append(anchor);break
        t=time.perf_counter()
        w=max((w for w in allowed if w<=min(cap,n-len(out))),default=1)
        tokens=lookup(history+[anchor],w-1,4)
        for i,x in enumerate(tokens):
            if x in eos:tokens=tokens[:i+1];break
        w=max((w for w in allowed if w<=len(tokens)+1),default=1)
        block=[anchor]+tokens[:w-1];phase["proposal"]+=time.perf_counter()-t
        if w==1:
            t=time.perf_counter();cache,p,_=forward(block,cache,False);sync()
            nxt=p[-1];good=1;m["target_calls"]+=1;phase["greedy"]+=time.perf_counter()-t
        else:
            cache,good,nxt,_,delta=round_fn(cache,block,forward,sync)
            if not 1<=good<=w:raise RuntimeError("invalid accepted width")
            m["rounds"]+=1;m["proposed"]+=w-1;m["accepted"]+=good-1
            m["partial_rounds"]+=int(good<w);m["target_calls"]+=delta["calls"]
            m.update({k:delta.get(k,0) for k in COUNTS if k!="calls"})
            m["chunk_calls"]+=delta.get("chunk_calls",0)
            phase.update({k:delta.get(k,0) for k in PHASES})
            size=delta.get("checkpoint_bytes",0);peak=max(peak,size)
            m["record_write_bytes"]+=delta.get("record_write_bytes",size)
            m["record_restore_read_bytes"]+=delta.get("record_restore_read_bytes",size//w if delta.get("checkpoint_commits") else 0)
            trace.update(json.dumps([len(out),block,good,nxt],separators=(",",":")).encode())
        out.extend(block[:good]);history.extend(block[:good]);anchor=nxt
        if out[-1] in eos:break
    sync()
    return out,dict(m,seconds=time.perf_counter()-start,tokens=len(out),
        trace=trace.hexdigest(),peak_record_bytes=peak,phase_seconds=dict(phase))


def paired(rows,method,control,expected,require_trace=False,draws=2000):
    """Fail closed on partial coverage, execution errors or divergent traces."""
    good=[];reason=None
    for r in rows:
        a=r["methods"].get(method,{});b=r["methods"].get(control,{})
        if not all(x.get("exact") and x.get("seconds",0)>0 and not x.get("error")
                   and not x.get("backend_failures") and not x.get("numerical_mismatches") for x in (a,b)):
            continue
        if require_trace and a.get("trace")!=b.get("trace"):continue
        good.append(r)
    result=dict(completed=len(good),expected=expected,comparable=len(good)==expected and expected>0)
    if not result["comparable"]:return result
    groups={}
    for r in good:
        a,b=r["methods"][method],r["methods"][control]
        totals=groups.setdefault(r["topic"],[0.,0.]);totals[0]+=b["seconds"];totals[1]+=a["seconds"]
    pairs=list(groups.values());rng=random.Random(273)
    vals=[]
    for _ in range(draws):
        sample=rng.choices(pairs,k=len(pairs));vals.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
    vals.sort()
    cg=[r["methods"][control] for r in good];mg=[r["methods"][method] for r in good]
    result.update(speedup=sum(x["seconds"] for x in cg)/sum(x["seconds"] for x in mg),
        interval=dict(low=vals[int(.025*draws)],high=vals[int(.975*draws)],clusters=len(pairs),
                      prompts=len({r["prompt_id"] for r in good}),draws=draws),
        partial_rounds=sum(x.get("partial_rounds",0) for x in mg),
        checkpoint_commits=sum(x.get("checkpoint_commits",0) for x in mg),
        replay_tokens=sum(x.get("replay_tokens",0) for x in mg),
        control_replay_tokens=sum(x.get("replay_tokens",0) for x in cg),
        peak_record_bytes=max(x.get("peak_record_bytes",0) for x in mg),
        control_peak_record_bytes=max(x.get("peak_record_bytes",0) for x in cg))
    result["recovery_gain_screen"]=bool(require_trace and result["partial_rounds"] and result["checkpoint_commits"]
        and result["control_replay_tokens"]>result["replay_tokens"] and len(pairs)>=5 and result["interval"]["low"]>1)
    return result
