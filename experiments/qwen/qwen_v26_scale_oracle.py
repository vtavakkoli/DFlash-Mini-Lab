"""Actual transactional oracle/controlled-prefix benchmarks and prompt lookup.

Oracle truth is used only to construct deliberately correct/incorrect proposals.
The target still verifies each block; no reference token is copied into output
without authoritative verification. Oracle timing never constitutes a real
model or deployable speedup claim.
"""
import math
import time
from collections import defaultdict
from experiments.qwen.qwen_v24_verify import verify_round


# Frozen, non-confirmation diagnostic prompts. They are never used for fit,
# calibration, or the independent 50-prompt performance claim.
CEILING_PROMPTS=(
    "Describe how salt crystals form in a shallow evaporating pond, with examples.",
    "Write an accessible explanation of urban stormwater drainage and its limitations.",
    "Explain why a sailboat can travel across the wind without drifting sideways.",
    "Write a short technical article about the function of a mechanical ventilation duct.",
    "Explain the relationship between pressure and altitude in ordinary language.",
    "Describe how a local community can document changes to a historical building.",
    "Write an explanatory comparison of tidal currents and currents in a river.",
    "Discuss the practical design choices in a protective case for delicate equipment.",
    "Explain how different shapes influence the stability of a floating object.",
    "Write a detailed beginner lesson on the mechanics of a hand-operated pump.",
)

def oracle_cases():return [("ceiling",q,None) for q in CEILING_PROMPTS]

def injected_block(truth,position,width,fraction,wrong_ids=(0,1)):
    """Force an exact accepted-prefix target for a known reference block."""
    block=list(truth[position:position+width])
    if not block:raise ValueError("empty reference suffix")
    k=len(block)-1
    accept=min(k,max(0,int(math.floor(k*fraction+0.5))))
    if accept<k:
        right=block[accept+1];block[accept+1]=next(x for x in wrong_ids if x!=right)
    return block,accept


def lookup(history,cap,max_ngram=4):
    """Longest recent n-gram match, strictly from committed token history.
    This is the standard prompt/history lookup idea, not V26's gate."""
    if cap<1:return []
    for n in range(min(max_ngram,len(history)-1),0,-1):
        suffix=history[-n:]
        for j in range(len(history)-n-1,-1,-1):
            if history[j:j+n]==suffix:
                return list(history[j+n:j+n+cap])
    return []


def delay_projection(seconds,rounds,delays_ms):
    return [{"delay_ms":float(d),"seconds":seconds+rounds*float(d)/1000,
             "proposal_seconds":rounds*float(d)/1000} for d in delays_ms]


def benchmark(forward,prompt,n,eos,snapshot,truth=None,width=8,fraction=1.,mode="full",
              checkpointer=None,lookup_ngram=4,sync=lambda:None,delay_ms=0.,allowed_widths=None,round_verifier=None):
    if width<2 or not (0<=fraction<=1) or delay_ms<0:
        raise ValueError("invalid width/fraction/delay")
    if mode not in ("full","checkpoint"):raise ValueError("invalid verification mode")
    if mode=="checkpoint" and checkpointer is None:raise ValueError("checkpoint unavailable")
    if truth is not None and not truth:raise ValueError("empty reference")
    # Prefer the largest calibrated width at the tail. A width not passing
    # preflight is never sent to checkpoint or block verification.
    allowed_widths=set(range(2,width+1)) if allowed_widths is None else set(allowed_widths)
    sync();started=time.perf_counter();history=list(prompt)
    t=time.perf_counter();cache,p,_=forward(history,None,False);nxt=p[-1]
    phase=defaultdict(float);phase["prefill"]+=time.perf_counter()-t
    out=[];counts=defaultdict(int);counts["target_calls"]=1
    exact=True;reason=None
    while len(out)<n:
        pos=len(out)
        if truth is not None and (pos>=len(truth) or nxt!=truth[pos]):
            exact=False;reason=f"oracle anchor mismatch at {pos}";break
        if nxt in eos or pos+1==n:
            out.append(nxt);break
        cap=min(width,n-pos,len(truth)-pos if truth is not None else n-pos)
        w=max((x for x in allowed_widths if x<=cap),default=1)
        if w<2:tokens=[];expected=None
        else:
            t=time.perf_counter()
            if truth is not None:
                block,expected=injected_block(truth,pos,w,fraction)
                tokens=block[1:]
            else:
                tokens=lookup(history+[nxt],w-1,lookup_ngram);expected=None
            # Truncate after EOS; don't verify tokens after an accepted EOS.
            if truth is None:
                for i,x in enumerate(tokens):
                    if x in eos:tokens=tokens[:i+1];break
                approved=max((v for v in allowed_widths if v<=len(tokens)+1),default=1)
                tokens=tokens[:approved-1]
            phase["proposal"]+=time.perf_counter()-t
        if not tokens:
            t=time.perf_counter();cache,p,_=forward([nxt],cache,False)
            phase["greedy"]+=time.perf_counter()-t
            committed=[nxt];nxt=p[-1];counts["target_calls"]+=1
        else:
            if delay_ms:
                t=time.perf_counter();deadline=t+delay_ms/1000
                # Actual wall delay for optional physical sensitivity run.
                while time.perf_counter()<deadline:pass
                phase["injected_delay"]+=time.perf_counter()-t
            block=[nxt]+tokens
            if round_verifier is not None:
                cache,good,nxt,_,m=round_verifier(cache,block,forward,mode,time.perf_counter,lambda:None)
            elif mode=="checkpoint":
                cache,good,nxt,_,m=checkpointer.round(cache,block)
            else:
                cache,good,nxt,_,m=verify_round(cache,block,forward,snapshot,"full")
            committed=block[:good]
            counts["target_calls"]+=m["calls"];counts["rounds"]+=1
            counts["proposed"]+=len(tokens);counts["accepted"]+=good-1
            for key in ("backend_failures","numerical_mismatches","screened_commits"):
                counts[key]+=m.get(key,0)
            counts["replays"]+=m["replays"];counts["replay_tokens"]+=m["replay_tokens"]
            counts["checkpoint_commits"]+=m.get("checkpoint_commits",0)
            counts["replay_tokens_avoided"]+=m.get("replay_tokens_avoided",0)
            for key,source in (("snapshot","snapshot_seconds"),("verification","verify_seconds"),
                     ("replay","replay_seconds"),("checkpoint_restore","checkpoint_seconds")):
                phase[key]+=m.get(source,0.)
            if expected is not None and (good-1!=expected or committed!=truth[pos:pos+good]):
                exact=False;reason=f"controlled rejection mismatch at {pos}: expected {expected}, accepted {good-1}"
                out.extend(committed);break
        out.extend(committed);history.extend(committed)
        if out[-1] in eos:break
    sync();seconds=time.perf_counter()-started
    result=dict(seconds=seconds,tokens=len(out),phase_seconds=dict(phase),
        exact_control=exact,error=reason,diagnostic_only=truth is not None,mode=mode,width=width,
        controlled_fraction=fraction if truth is not None else None,delay_ms=delay_ms)
    for k in ("target_calls","rounds","proposed","accepted","replays","replay_tokens","checkpoint_commits","replay_tokens_avoided","backend_failures","numerical_mismatches","screened_commits"):
        result[k]=counts[k]
    return out,result


def audited_oracle(data,name):
    """Return whether a complete diagnostic has identical raw token IDs.

    Check both greedy controls as well as the actual candidate, not merely
    the candidate's summary. Valid for smoke (one prompt), while admission
    separately imposes the larger screening budget.
    """
    summary=data.get("summary",{})
    rows=data.get("rows",[])
    n=data.get("expected")
    config=data.get("config",{})
    if not isinstance(n,int) or n<1 or len(rows)!=n:
        return False
    if n!=min(len(CEILING_PROMPTS),config.get("limit",0))*config.get("repeats",0):
        return False
    expected={(q,r) for q in CEILING_PROMPTS[:config["limit"]] for r in range(config["repeats"])}
    seen={(r.get("question"),r.get("repeat")) for r in rows}
    if seen!=expected:return False
    for method in ("baseline","optimized_greedy",name):
        m=summary.get(method,{})
        if not m.get("all_exact") or m.get("completed")!=n or m.get("expected")!=n:
            return False
    for r in rows:
        ref=r.get("baseline_ids")
        if not isinstance(ref,list) or not ref:return False
        for method in ("baseline","optimized_greedy",name):
            if (r.get(method+"_ids")!=ref or not r.get(method+"_exact")
                or not r.get(method,{}).get("exact_control",True)):
                return False
        if name.startswith("oracle_"):
            m=r.get(name,{})
            if m.get("controlled_fraction")==1. and m.get("proposed")!=m.get("accepted"):
                return False
    return True


def execution_policy(config):
    """Old diagnostic files retain their explicit flags; never infer that
    their native/last-logits path matches the new safe defaults."""
    return dict(native_greedy=config.get("native_greedy",True),
                last_logits=config.get("last_logits",True),
                verify_backend=config.get("verify_backend","auto"),
                checkpoint_mode=config.get("checkpoint_mode","auto"))
