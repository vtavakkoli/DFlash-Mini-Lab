"""Prefix-aware cost-calibrated decoding with an auditable wall-time ledger."""
import math
import time
from collections import defaultdict
from experiments.qwen.qwen_v24_decode import TargetForward,RetrievalConfidence,cut_eos
from experiments.qwen.qwen_v24_verify import verify_round,monotone_survival
from experiments.qwen.run_qwen_v20 import EvidenceIndex,Config

PHASES=("prefill","retrieval","gate","proposal","routing","snapshot","verification",
        "checkpoint_restore","replay","checkpoint_failed","greedy","commit","other")


def choose_horizon(runtime,table,cap,prior,context,greedy,gate_cost,min_gain,
                   adaptive=True,bypass=True,force_eager=False):
    """Choose one horizon BEFORE generating candidates, using only calibrated
    context survival and measured costs. The actual draft is verified later."""
    horizons=runtime.available(cap)
    if not horizons:return None,None
    if not adaptive:horizons=horizons[-1:]
    if prior is None:return horizons[-1],None
    best=None;kbest=None
    for k in horizons:
        cost=(runtime.details[str(k)]["candidates"]["eager"]["p90_ms"]/1000
              if force_eager else runtime.cost(k))
        p=table.choose([0]*k,prior[:k],context,greedy,cost+gate_cost,min_gain)
        if p is not None and (best is None or p["saved_seconds"]>best["saved_seconds"]):
            best=p;kbest=k
    if kbest is None and not bypass:kbest=horizons[0] if adaptive else horizons[-1]
    return kbest,best


def decode(model,ids,limit,eos,drafter,net,runtime,vocab,prior,a,table,snapshotter,checkpointer=None,
           greedy_only=False,bypass=True,adaptive=True,force_eager=False,round_verifier=None):
    import torch
    sync=lambda:torch.cuda.synchronize(ids.device)
    phase_sync=sync if a.sync_phases else (lambda:None)
    def clock():phase_sync();return time.perf_counter()
    ledger={k:0. for k in PHASES}
    def charge(key,start):
        value=clock()-start;ledger[key]+=value;return value
    forward=TargetForward(model,ids.device,hidden=not greedy_only and (runtime is not None or not getattr(a,"local_no_hidden",False)),last_logits=a.last_logits)
    config=Config(width=a.width);token_map={t:i for i,t in enumerate(vocab)}
    confidence=RetrievalConfidence(prior,a.width);history=ids[0].tolist()
    index=EvidenceIndex(history) if not greedy_only and a.source!="latent" else None
    output=[];calls=0;greedy_steps=0;next_query=getattr(a,"neural_warmup",2);next_retrieval=2
    neural_interval=getattr(a,"neural_query_interval",a.query_interval)
    probes_left={"direct":a.explore_neural,"local_strong":a.explore_retrieval}
    stats={key:dict(accepted=0,proposed=0,blocks=0,replays=0,replay_tokens=0,
        boundary_rejections=0,committed_chunks=0,full_blocks=0,snapshot_seconds=0.,
        verify_seconds=0.,replay_seconds=0.,draft_seconds=0.,seconds=0.,queries=0,
        gate_skips=0,profitable=0,forced_probes=0,max_draft=0,estimated_saved_seconds=0.,
        predicted_accepted=0.,checkpoint_commits=0,replay_tokens_avoided=0,
        checkpoint_bytes=0,checkpoint_seconds=0.) for key in ("local","ngram","direct")}
    mode_counts=defaultdict(int);horizon_counts=defaultdict(int)
    greedy_time=min(x["median_seconds"] for x in table.report["greedy"])
    online_scale=1.;reject_streak=0;gate_queries=0;gate_skips=0;cooldown_skips=0;checkpoint_failures=0;checkpoint_errors=[]
    before=dict(runtime.calls) if runtime else {}
    checkpoint_before=checkpointer.hits if checkpointer else 0
    with torch.inference_mode():
        sync();started=time.perf_counter();t=clock()
        cache,pred,hidden=forward(history,None,False);calls+=1
        charge("prefill",t);nxt=pred[-1]
        while len(output)<limit:
            if nxt in eos or (getattr(a,"skip_final_forward",False) and len(output)+1==limit):output.append(nxt);break
            cap=min(a.width-1,limit-len(output)-1);position=len(output)
            best=None;key=None;family=None;forced=False;round_start=time.perf_counter()
            if not greedy_only and cap>0 and position>=min(2,getattr(a,"neural_warmup",2)):
                if index is not None and position>=next_retrieval:
                    t=clock();cand=index.evidence(nxt,cap,config.min_match,1);local_time=charge("retrieval",t)
                    stats["local"]["queries"]+=1;stats["local"]["draft_seconds"]+=local_time
                    candidates=[]
                    if cand.tokens and cand.plausible(config):
                        candidates.append(("local_strong" if cand.strong(config) else "local_weak","local",cut_eos(cand.tokens[:cap],eos),local_time))
                    t=clock();ng=drafter.propose(history[-7:]+[nxt],cap);ngtime=charge("retrieval",t)
                    stats["ngram"]["queries"]+=1;stats["ngram"]["draft_seconds"]+=ngtime
                    if ng:candidates.append(("ngram","ngram",cut_eos(ng,eos),ngtime))
                    t=clock()
                    for source,fam,tokens,cost in candidates:
                        p=confidence.predict(source,len(tokens))
                        proposal=table.choose(tokens,p,len(history),greedy_time,cost,a.min_gain)
                        probe=False
                        if proposal is None and probes_left.get(source,0)>0:
                            proposal=table.choose(tokens,[1.]*len(tokens),len(history),greedy_time,cost,a.min_gain)
                            probe=proposal is not None
                        if proposal is not None and (best is None or proposal["saved_seconds"]>best["saved_seconds"]):
                            best,key,family,forced=proposal,source,fam,probe
                    charge("routing",t)
                    if best is None:next_retrieval=position+a.query_interval
                if best is None and runtime is not None:
                    if position<next_query:cooldown_skips+=1
                    else:
                        sm=stats["direct"];next_query=position+neural_interval
                        cap_neural=min(cap,net.horizon)
                        # Cheap context gate before any sequential proposal.
                        # Calibrated probability is shrunk by observed misses.
                        t=clock();anchor=torch.tensor([token_map.get(nxt,net.oov)],device=ids.device)
                        prior_survival=None
                        if bypass or adaptive:
                            prior_survival=monotone_survival([x*online_scale for x in net.gate_survival(hidden,anchor)[0].tolist()])
                            gate_queries+=1
                        gate_cost=charge("gate",t)
                        t=clock()
                        k,pre=choose_horizon(runtime,table,cap_neural,prior_survival,len(history),greedy_time,
                              gate_cost,a.min_gain,adaptive,bypass and not probes_left["direct"],force_eager)
                        charge("routing",t)
                        if k is None:
                            gate_skips+=1;sm["gate_skips"]+=1
                            next_query=max(next_query,position+getattr(a,"neural_gate_cooldown",0))
                        else:
                            t=clock();guess,prob=runtime.propose(hidden,anchor,k,force_eager)
                            qcost=charge("proposal",t);sm["queries"]+=1;sm["draft_seconds"]+=qcost
                            horizon_counts[k]+=1
                            tokens=[]
                            for guess_id in guess[:k]:
                                if guess_id>=len(vocab):break
                                tokens.append(vocab[guess_id])
                            tokens=cut_eos(tokens,eos)
                            p=monotone_survival([v*online_scale for v in prob[:len(tokens)]])
                            # Conservative joint bound: do not claim independent
                            # gate and proposal probabilities or multiply them.
                            if prior_survival is not None and bypass:
                                p=[min(x,y) for x,y in zip(p,prior_survival)]
                            measured=runtime.details[str(k)]["candidates"]["eager"]["p90_ms"]/1000 if force_eager else runtime.cost(k)
                            t=clock();proposal=table.choose(tokens,p,len(history),greedy_time,gate_cost+max(measured,qcost),a.min_gain)
                            probe=False
                            if proposal is None and tokens and probes_left["direct"]>0:
                                for w in sorted(table.widths,reverse=True):
                                    if w-1<=len(tokens) and math.isfinite(table.cost(w,"full",0,len(history))):
                                        proposal=dict(tokens=tokens[:w-1],survival=p[:w-1],mode="full",saved_seconds=0.,gain=0.)
                                        probe=True;break
                            charge("routing",t)
                            if proposal is not None:best,key,family,forced=proposal,"direct","direct",probe
                            else:sm["gate_skips"]+=1
            if best is None:
                t=clock();cache,pred,hidden=forward([nxt],cache,False);calls+=1
                cost=charge("greedy",t);greedy_time=.9*greedy_time+.1*cost
                committed=[nxt];nxt=pred[-1];greedy_steps+=1
            else:
                tokens=best["tokens"];block=[nxt]+tokens;mode=best["mode"];sm=stats[family]
                if round_verifier is not None:
                    cache,good,nxt,hidden,m=round_verifier(cache,block,forward,mode,clock,phase_sync)
                elif mode=="checkpoint":
                    t=clock();attempted=checkpointer.target_calls if checkpointer else 0
                    try:
                        if checkpointer is None or len(block) not in checkpointer.widths:raise RuntimeError("unapproved checkpoint width")
                        cache,good,nxt,hidden,m=checkpointer.round(cache,block,phase_sync)
                    except (ValueError,TypeError,AttributeError,RuntimeError) as exc:
                        # The committed cache is untouched; use the conservative
                        # V24 transaction and permanently disable this width.
                        if "out of memory" in str(exc).lower():raise
                        charge("checkpoint_failed",t);checkpoint_failures+=1
                        checkpoint_errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
                        if checkpointer:calls+=checkpointer.target_calls-attempted
                        if checkpointer:checkpointer.widths.discard(len(block))
                        # No further checkpoint attempts in this decode after a failure.
                        table=type(table)(table.report,checkpoint=False)
                        mode="full";cache,good,nxt,hidden,m=verify_round(cache,block,forward,snapshotter.clone,mode,clock)
                    else:pass
                else:cache,good,nxt,hidden,m=verify_round(cache,block,forward,snapshotter.clone,mode,clock)
                calls+=m["calls"];committed=block[:good]
                ledger["snapshot"]+=m["snapshot_seconds"];ledger["verification"]+=m["verify_seconds"]
                ledger["replay"]+=m["replay_seconds"];ledger["checkpoint_restore"]+=m.get("checkpoint_seconds",0.)
                elapsed=time.perf_counter()-round_start;saved=good*greedy_time-elapsed
                sm["accepted"]+=good-1;sm["proposed"]+=len(tokens);sm["blocks"]+=1
                sm["max_draft"]=max(sm["max_draft"],len(tokens));sm["seconds"]+=elapsed
                sm["profitable"]+=int(saved>0);sm["full_blocks"]+=int(good==len(block))
                sm["estimated_saved_seconds"]+=saved;sm["predicted_accepted"]+=sum(best["survival"])
                for k in ("replays","replay_tokens","boundary_rejections","committed_chunks","snapshot_seconds",
                    "verify_seconds","replay_seconds","checkpoint_commits","replay_tokens_avoided","checkpoint_bytes","checkpoint_seconds"):
                    sm[k]+=m.get(k,0)
                if round_verifier is not None:
                    for k in ("backend_failures","numerical_mismatches","screened_commits"):
                        sm[k]=sm.get(k,0)+m.get(k,0)
                mode_counts[mode]+=1
                if forced:probes_left[key]-=1;sm["forced_probes"]+=1
                if family=="direct":
                    expected=max(.1,sum(best["survival"]))
                    online_scale=min(1.,.8*online_scale+.2*min(1.,(good-1)/expected))
                    reject_streak=reject_streak+1 if good==1 else 0
                    if saved<0 and bypass:next_query=position+max(neural_interval,min(128,8*2**min(4,reject_streak)))
                else:
                    confidence.observe(key,len(tokens),good-1)
                    if saved<0:next_retrieval=position+a.query_interval
            t=clock();output.extend(committed);history.extend(committed)
            if index is not None:index.extend(committed)
            charge("commit",t)
            if output[-1] in eos:break
        sync();elapsed=time.perf_counter()-started
    # CPU wall accounting is disjoint. With asynchronous default timing,
    # snapshot GPU work may be charged to later synchronized verification.
    ledger["other"]=elapsed-sum(ledger.values())
    if ledger["other"]< -1e-5:raise RuntimeError("overlapping phase timing ledger")
    ledger["other"]=max(0.,ledger["other"])
    return output,dict(seconds=elapsed,tokens=len(output),target_calls=calls,greedy_steps=greedy_steps,
        proposed=sum(s["proposed"] for s in stats.values()),accepted=sum(s["accepted"] for s in stats.values()),
        sources=stats,verification_modes=dict(mode_counts),phase_seconds=ledger,
        timing_mode="synchronized_diagnostic" if a.sync_phases else "wall_boundaries",
        gate_queries=gate_queries,context_gate_skips=gate_skips,cooldown_skips=cooldown_skips,
        horizon_counts=dict(horizon_counts),checkpoint_failures=checkpoint_failures,checkpoint_errors=checkpoint_errors,
        checkpoint_kernel_calls=(checkpointer.hits-checkpoint_before if checkpointer else 0),
        proposal_backend_calls={k:v-before.get(k,0) for k,v in runtime.calls.items()} if runtime else {})
