"""Standard prompt lookup and small-assistant speculative decoding controls.

The draft is untrusted. All candidates use the same screened target verifier.
The assistant cache is transactional and synchronized only to committed IDs.
These are in-repository implementations, not claims of running DFlash/EAGLE.
"""
import time
from collections import Counter
from experiments.qwen.qwen_v26_scale_oracle import lookup


def tokenizer_compatible(target,assistant):
    """Require identical token->ID map, EOS and special IDs. No remapping."""
    return target.get_vocab()==assistant.get_vocab() and target.eos_token_id==assistant.eos_token_id and (
           set(target.all_special_ids)==set(assistant.all_special_ids))


class Assistant:
    def __init__(self,forward,snapshot):
        self.forward=forward;self.snapshot=snapshot
        self.cache=None;self.aligned=0;self.base=None;self.trial=None
        self.calls=0;self.tokens=0;self.trial_aligned=0;self.guess=[]
    def propose(self,history,anchor,k,eos):
        if k<1:return []
        if not 0<=self.aligned<=len(history):raise RuntimeError("assistant cache alignment invalid")
        missing=list(history[self.aligned:])+[anchor]
        self.base,p,_=self.forward(missing,self.cache,False);self.calls+=1;self.tokens+=len(missing)
        self.aligned=len(history)+1
        self.trial,_=self.snapshot(self.base);nxt=p[-1];out=[]
        for i in range(k):
            out.append(nxt)
            if nxt in eos or i+1==k:break
            self.trial,p,_=self.forward([nxt],self.trial,False);self.calls+=1;self.tokens+=1;nxt=p[-1]
        self.guess=out
        self.trial_aligned=self.aligned+len(out)-1
        return out
    def commit(self,committed):
        # The anchor is already in base. The last guessed token never entered
        # the trial. A failed or truncated proposal cannot commit trial state.
        if list(committed[1:])==self.guess and self.guess:
            self.cache=self.trial;self.aligned=self.trial_aligned
        else:self.cache=self.base
        self.base=self.trial=None;self.guess=[]


def compare(forward,prompt,n,eos,verifier,width=8,max_ngram=4,assistant=None,sync=lambda:None):
    """Fixed maximum horizon standard speculative decoding. Select the
    largest admitted width <= the available draft; use checkpoint where
    admitted, otherwise the screened full transaction. No oracle input."""
    if width<2:raise ValueError("width must be >=2")
    full=set(verifier.selected);cp=set(verifier.cp.widths) if verifier.cp else set()
    allowed=full|cp
    sync();start=time.perf_counter();history=list(prompt)
    t=time.perf_counter();cache,p,_=forward(history,None,False);anchor=p[-1]
    phase=Counter(prefill=time.perf_counter()-t);counts=Counter(target_calls=1)
    out=[]
    while len(out)<n:
        if anchor in eos or len(out)+1==n:out.append(anchor);break
        cap=min(width,n-len(out));w=max((v for v in allowed if v<=cap),default=1)
        t=time.perf_counter();tokens=[]
        if w>=2:
            if assistant:tokens=assistant.propose(history,anchor,w-1,eos)
            else:tokens=lookup(history+[anchor],w-1,max_ngram)
        for i,x in enumerate(tokens):
            if x in eos:tokens=tokens[:i+1];break
        approved=max((v for v in allowed if v<=len(tokens)+1),default=1)
        tokens=tokens[:approved-1];phase["proposal"]+=time.perf_counter()-t
        if not tokens:
            t=time.perf_counter();cache,p,_=forward([anchor],cache,False)
            phase["greedy"]+=time.perf_counter()-t;counts["target_calls"]+=1
            committed=[anchor];nxt=p[-1]
        else:
            block=[anchor]+tokens;mode="checkpoint" if len(block) in cp else "full"
            cache,good,nxt,_,m=verifier.round(cache,block,forward,mode)
            committed=block[:good]
            counts["target_calls"]+=m["calls"];counts["rounds"]+=1
            counts["proposed"]+=len(tokens);counts["accepted"]+=good-1
            for key in ("replay_tokens","backend_failures","numerical_mismatches","screened_commits","checkpoint_commits","replay_tokens_avoided"):
                counts[key]+=m.get(key,0)
            for key in ("snapshot_seconds","verify_seconds","replay_seconds","checkpoint_seconds"):
                phase[key]+=m.get(key,0.)
        # If no width was available, the assistant was not called; it can
        # catch up using the actual committed history at its next query.
        if assistant and assistant.base is not None:assistant.commit(committed)
        out.extend(committed);history.extend(committed);anchor=nxt
        if out[-1] in eos:break
    sync()
    return out,dict(seconds=time.perf_counter()-start,tokens=len(out),phase_seconds=dict(phase),
        assistant_calls=assistant.calls if assistant else 0,assistant_tokens=assistant.tokens if assistant else 0,
        **{k:counts[k] for k in ("target_calls","rounds","proposed","accepted","screened_commits","checkpoint_commits",
                                "replay_tokens","replay_tokens_avoided","backend_failures","numerical_mismatches")})
