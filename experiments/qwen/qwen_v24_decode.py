"""V24.3/4: calibrated cost-aware retrieval/direct/spectral decoding."""
import inspect
import math
import time
from collections import defaultdict
from experiments.qwen.qwen_v24_verify import CostTable,verify_round,monotone_survival
from experiments.qwen.run_qwen_v20 import EvidenceIndex,Config,wilson_lower


class TargetForward:
    def __init__(self,model,device,hidden=True,last_logits=False):
        self.model,self.device,self.hidden=model,device,hidden
        self.last_logits=last_logits and "logits_to_keep" in inspect.signature(model.forward).parameters

    def __call__(self,tokens,cache,verify):
        import torch
        kw=dict(input_ids=torch.tensor([tokens],device=self.device),
                past_key_values=cache,use_cache=True,output_hidden_states=self.hidden)
        if self.last_logits and not verify:
            kw["logits_to_keep"]=1
        state=self.model(**kw)
        predicted=state.logits[0].argmax(-1).tolist() if verify else [int(state.logits[0,-1].argmax())]
        hidden=state.hidden_states[-1][0,-1].detach().float().unsqueeze(0) if self.hidden else None
        return state.past_key_values,predicted,hidden


class RetrievalConfidence:
    """Calibrated prefix survival by source/evidence regime, updated with
    observed target verification. Wilson-style shrinkage is a heuristic,
    not an independent-token confidence interval."""
    def __init__(self,prior,width):
        self.width=width
        self.counts={}
        for name in ("local_strong","local_weak","ngram"):
            p=prior.get(name,{})
            self.counts[name]=[list(p.get(k,[0]*(width-1)))[:width-1] for k in ("at_risk","prefix")]

    def predict(self,name,n):
        trials,success=self.counts[name]
        # If calibration did not observe a long prefix, its survival is unknown.
        return monotone_survival([wilson_lower(success[j],trials[j],.84) for j in range(min(n,len(trials)))])

    def observe(self,name,n,accepted):
        trials,success=self.counts[name]
        for j in range(n):
            trials[j]+=1
            success[j]+=int(j<accepted)


def cut_eos(tokens,eos):
    for i,t in enumerate(tokens):
        if t in eos:return tokens[:i+1]
    return tokens


def decode(model,ids,limit,eos,drafter,net,vocab,prior,a,table,snapshotter,
           full_only=False,greedy_only=False,neural_cost=0.):
    """Time the same cache and target model. No benchmark future tokens are
    used in routing. All accepted tokens come from target verification."""
    import torch
    sync=lambda:torch.cuda.synchronize(ids.device)
    forward=TargetForward(model,ids.device,hidden=not greedy_only,last_logits=a.last_logits)
    config=Config(width=a.width)
    token_map={t:i for i,t in enumerate(vocab)}
    confidence=RetrievalConfidence(prior,a.width)
    history=ids[0].tolist()
    index=EvidenceIndex(history) if not greedy_only and a.source!="latent" else None
    output=[];calls=0;greedy_steps=0;next_query=2;next_retrieval=2
    probes_left={"direct":a.explore_neural,"local_strong":a.explore_retrieval}
    source_stats={key:dict(accepted=0,proposed=0,blocks=0,replays=0,replay_tokens=0,
        boundary_rejections=0,committed_chunks=0,full_blocks=0,snapshot_seconds=0.,
        verify_seconds=0.,replay_seconds=0.,draft_seconds=0.,seconds=0.,queries=0,
        gate_skips=0,profitable=0,forced_probes=0,max_draft=0,estimated_saved_seconds=0.,
        predicted_accepted=0.) for key in ("local","ngram","direct")}
    mode_counts=defaultdict(int)
    profile_greedy=min(x["median_seconds"] for x in table.report["greedy"])
    greedy_time=profile_greedy
    optimistic_checked=0; optimistic_possible=False
    observed_direct=1.
    with torch.inference_mode():
        sync(); started=time.perf_counter()
        cache,pred,hidden=forward(history,None,False);calls+=1
        nxt=pred[-1]
        while len(output)<limit:
            if nxt in eos:
                output.append(nxt);break
            cap=min(a.width-1,limit-len(output)-1)
            position=len(output); best=None; best_source=None; best_family=None; forced=False
            round_start=time.perf_counter()
            if not greedy_only and cap>0 and position>=2:
                if index is not None and position>=next_retrieval:
                    # Only use plausible local evidence; ngram is calibrated separately.
                    t=time.perf_counter()
                    cand=index.evidence(nxt,cap,config.min_match,1)
                    local_time=time.perf_counter()-t
                    sm=source_stats["local"];sm["queries"]+=1;sm["draft_seconds"]+=local_time
                    candidates=[]
                    if cand.tokens and cand.plausible(config):
                        candidates.append(("local_strong" if cand.strong(config) else "local_weak",
                                           "local",cut_eos(cand.tokens[:cap],eos),local_time))
                    t=time.perf_counter()
                    ng=drafter.propose(history[-7:]+[nxt],cap)
                    ng_time=time.perf_counter()-t
                    sm=source_stats["ngram"];sm["queries"]+=1;sm["draft_seconds"]+=ng_time
                    if ng:candidates.append(("ngram","ngram",cut_eos(ng,eos),ng_time))
                    for key,family,tokens,qcost in candidates:
                        p=confidence.predict(key,len(tokens))
                        proposal=table.choose(tokens,p,len(history),greedy_time,qcost,a.min_gain,full_only)
                        # A bounded, explicitly labelled strong-evidence bootstrap.
                        probe=False
                        if proposal is None and probes_left.get(key,0)>0:
                            proposal=table.choose(tokens,[1.]*len(tokens),len(history),greedy_time,qcost,a.min_gain,full_only)
                            probe=proposal is not None
                        if proposal is not None and (best is None or proposal["saved_seconds"]>best["saved_seconds"]):
                            best,best_source,best_family,forced=proposal,key,family,probe
                    if best is None: next_retrieval=position+a.query_interval
                if best is None and net is not None and position>=next_query:
                    family="direct";sm=source_stats[family]
                    cap_neural=min(cap,net.horizon)
                    # Do not even run the drafter if perfect acceptance could not
                    # repay the measured verification budget. Recheck periodically.
                    next_query=position+a.query_interval
                    if position>=optimistic_checked:
                        optimistic_possible=table.choose([0]*cap_neural,[1.]*cap_neural,len(history),
                            greedy_time,neural_cost,a.min_gain,full_only) is not None
                        optimistic_checked=position+max(16,a.query_interval)
                    if optimistic_possible or probes_left["direct"]>0:
                        t=time.perf_counter()
                        anchor=torch.tensor([token_map.get(nxt,net.oov)],device=ids.device)
                        guesses,f,aux=net.propose_batch(hidden,anchor)
                        probs=net.survival(f,aux)[0].tolist()
                        tokens=[]
                        for i in guesses[0].tolist()[:cap_neural]:
                            if i>=len(vocab):break
                            tokens.append(vocab[i])
                        tokens=cut_eos(tokens,eos)
                        qcost=time.perf_counter()-t
                        sm["queries"]+=1;sm["draft_seconds"]+=qcost
                        survival=monotone_survival([p*observed_direct for p in probs[:len(tokens)]])
                        proposal=table.choose(tokens,survival,len(history),greedy_time,max(neural_cost,qcost),
                                              a.min_gain,full_only)
                        probe=False
                        if proposal is None and tokens and probes_left["direct"]>0:
                            # Diagnostic-only forced block. Use a preflight-passing
                            # strategy, never a width rejected by the profile.
                            for w in sorted(table.widths,reverse=True):
                                if w-1>len(tokens):continue
                                cost=table.cost(w,"full",0,len(history))
                                if math.isfinite(cost):
                                    proposal=dict(tokens=tokens[:w-1],survival=survival[:w-1],
                                        mode="full",saved_seconds=0.,gain=0.)
                                    probe=True;break
                        if proposal is not None:
                            best,best_source,best_family,forced=proposal,"direct","direct",probe
                    if best is None:sm["gate_skips"]+=1
            if best is None:
                t=time.perf_counter()
                cache,pred,hidden=forward([nxt],cache,False);calls+=1
                cost=time.perf_counter()-t
                greedy_time=.9*greedy_time+.1*cost
                committed=[nxt];nxt=pred[-1];greedy_steps+=1
            else:
                tokens=best["tokens"];block=[nxt]+tokens
                sm=source_stats[best_family]
                cache,good,nxt,hidden,m=verify_round(cache,block,forward,snapshotter.clone,best["mode"])
                calls+=m["calls"];committed=block[:good]
                elapsed=time.perf_counter()-round_start
                saved=good*greedy_time-elapsed
                sm["accepted"]+=good-1;sm["proposed"]+=len(tokens);sm["blocks"]+=1
                sm["max_draft"]=max(sm["max_draft"],len(tokens))
                sm["seconds"]+=elapsed;sm["profitable"]+=int(saved>0)
                sm["full_blocks"]+=int(good==len(block))
                sm["estimated_saved_seconds"]+=saved
                sm["predicted_accepted"]+=sum(best["survival"])
                for key in ("replays","replay_tokens","boundary_rejections","committed_chunks",
                            "snapshot_seconds","verify_seconds","replay_seconds"):sm[key]+=m[key]
                mode_counts[best["mode"]]+=1
                if forced:
                    probes_left[best_source]-=1;sm["forced_probes"]+=1
                if best_family=="direct":
                    expected=max(.1,sum(best["survival"]))
                    observed_direct=min(1.,.8*observed_direct+.2*min(1.,(good-1)/expected))
                    if saved<0:next_query=position+max(a.query_interval,32)
                else:
                    confidence.observe(best_source,len(tokens),good-1)
                    if saved<0:next_retrieval=position+a.query_interval
            output.extend(committed);history.extend(committed)
            if index is not None:index.extend(committed)
            if output[-1] in eos:break
        sync();elapsed=time.perf_counter()-started
    return output,dict(seconds=elapsed,tokens=len(output),target_calls=calls,
        proposed=sum(s["proposed"] for s in source_stats.values()),
        accepted=sum(s["accepted"] for s in source_stats.values()),greedy_steps=greedy_steps,
        sources=source_stats,verification_modes=dict(mode_counts))
