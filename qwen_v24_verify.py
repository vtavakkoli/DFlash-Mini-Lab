"""V24.0/1/3: profiled transactional verification with safe prefix commits.

No recurrent-cache cropping or speculative state surgery. Whole verified chunks
are committed; the first wrong token is never committed. A failed chunk replays
only its verified prefix. Single-token/anchor chunks need no trial snapshot.
"""
import math
import statistics
import time
from functools import lru_cache
from collections import defaultdict


def modes(width):
    return ["full","anchor"] + (["chunk2"] if width>2 else []) + (["chunk4"] if width>4 else [])


def chunk_size(mode,offset,remaining):
    if mode=="full":
        return remaining
    if mode=="anchor":
        return 1 if offset==0 else remaining
    if mode in ("chunk2","chunk4"):
        return min(int(mode[-1]),remaining)
    raise ValueError(f"unknown verification mode {mode}")


def verify_round(cache,block,forward,snapshot,mode="full",clock=time.perf_counter):
    """block[0] is known from the committed cache. Return verified prefix and
    its real final cache/logit/hidden state. forward returns (cache, ids, hidden).
    Every call after the first chunk starts with a token already checked by the
    preceding chunk. A rejected trial is discarded, never cropped.
    """
    if not block:
        raise ValueError("empty verification block")
    stats=dict(calls=0,snapshots=0,shared_bytes=0,snapshot_seconds=0.,
               verify_seconds=0.,replay_seconds=0.,replays=0,replay_tokens=0,
               committed_chunks=0,boundary_rejections=0,verified_tokens=0)
    offset=0
    while offset<len(block):
        size=chunk_size(mode,offset,len(block)-offset)
        part=block[offset:offset+size]
        if size>1:
            t=clock()
            trial,shared=snapshot(cache)
            stats["snapshot_seconds"]+=clock()-t
            stats["snapshots"]+=1
            stats["shared_bytes"]+=shared
        else:
            trial=cache
        t=clock()
        trial,predicted,hidden=forward(part,trial,size>1)
        stats["verify_seconds"]+=clock()-t
        stats["calls"]+=1
        stats["verified_tokens"]+=size
        if len(predicted)!=size:
            raise RuntimeError("verification forward returned incorrect logit count")
        good=1
        for guess,truth in zip(part[1:],predicted[:-1]):
            if guess!=truth:
                break
            good+=1
        if good<size:
            # Preserve earlier committed chunks; only this failed chunk is replayed.
            t=clock()
            del trial
            cache,predicted,hidden=forward(part[:good],cache,False)
            stats["replay_seconds"]+=clock()-t
            stats["calls"]+=1
            stats["replays"]+=1
            stats["replay_tokens"]+=good
            return cache,offset+good,predicted[-1],hidden,stats
        cache=trial
        offset+=size
        stats["committed_chunks"]+=1
        # The next proposed token is compared before any speculative computation
        # for that chunk; an anchor-first rejection is just an ordinary greedy step.
        if offset<len(block) and block[offset]!=predicted[-1]:
            stats["boundary_rejections"]+=1
            break
    return cache,offset,predicted[-1],hidden,stats


def monotone_survival(values):
    out=[]
    prev=1.
    for value in values:
        value=float(value)
        prev=min(prev,max(0.,value)) if math.isfinite(value) else 0.
        out.append(prev)
    return out


def prefix_distribution(survival):
    s=[1.]+monotone_survival(survival)+[0.]
    return [s[i]-s[i+1] for i in range(len(s)-1)]


def percentile(values,q=.9):
    return sorted(values)[min(len(values)-1,max(0,math.ceil(q*len(values))-1))]


def outcome_points(width):
    k=width-1
    return list(range(k+1)) if k<=8 else sorted({0,1,k//2,k-1,k})


class CostTable:
    """Conservative measured p90 table, indexed by context, width, mode and
    accepted prefix. Unmeasured outcomes use the slower adjacent sample.
    A width/mode that fails correctness preflight anywhere is never routed.
    """
    def __init__(self,report):
        self.report=report
        bad={(r["width"],r["mode"]) for r in report["rounds"] if not r["exact"]}
        self.data=defaultdict(dict)
        for r in report["rounds"]:
            if (r["width"],r["mode"]) not in bad:
                self.data[(r["context"],r["width"],r["mode"])][r["accepted"]]=r["p90_seconds"]
        self.contexts=sorted({key[0] for key in self.data})
        self.widths=sorted({key[1] for key in self.data})
        self.disabled=sorted(bad)

    @lru_cache(maxsize=131072)
    def cost(self,width,mode,accepted,context):
        keys=[key for key in self.data if key[1:]==(width,mode)]
        if not keys:
            return math.inf
        # For lengths outside the profile select the worst measured context.
        if context>max(k[0] for k in keys):
            selected=keys
        else:
            selected=[min((k for k in keys if k[0]>=context),key=lambda k:k[0])]
        def lookup(d):
            if accepted in d:
                return d[accepted]
            lo=max((k for k in d if k<accepted),default=min(d))
            hi=min((k for k in d if k>accepted),default=max(d))
            return max(d[lo],d[hi])
        return max(lookup(self.data[key]) for key in selected)

    def choose(self,tokens,survival,context,greedy,query_cost=0.,min_gain=1.05,only_full=False):
        best=None
        # Bucket context once; cache lookup avoids a Python scan per outcome.
        context=next((c for c in self.contexts if c>=context),max(self.contexts,default=0)+1)
        survival=monotone_survival(survival)
        for width in self.widths:
            k=width-1
            if k<1 or k>min(len(tokens),len(survival)):
                continue
            p=prefix_distribution(survival[:k])
            expected=1.+sum(survival[:k])
            for mode in (["full"] if only_full else modes(width)):
                costs=[self.cost(width,mode,i,context) for i in range(k+1)]
                if any(not math.isfinite(c) for c in costs):
                    continue
                cost=query_cost+sum(x*c for x,c in zip(p,costs))
                if cost<=0:
                    continue
                gain=expected*greedy/cost
                saved=expected*greedy-cost
                if gain>=min_gain and (best is None or saved>best["saved_seconds"]):
                    best=dict(tokens=list(tokens[:k]),survival=survival[:k],mode=mode,
                              gain=gain,saved_seconds=saved,expected_commits=expected,
                              estimated_seconds=cost)
        return best


def profile(forward,snapshot,contexts,widths,repeats=2,sync=lambda:None,emit=None):
    """Profile genuine sequential reference continuations on calibration-only
    contexts. Each forced mismatch is injected into the proposed tokens, not
    the target. Verify both committed prefix and two subsequent greedy IDs.
    contexts contain (context token count, initial cache, next id).
    """
    if repeats<1 or not contexts or any(w<2 for w in widths):
        raise ValueError("invalid verification profile")
    rows=[]; greedy=[]
    total=len(contexts)*sum(len(modes(w))*len(outcome_points(w)) for w in widths)
    for context,base,nxt in contexts:
        cache,_=snapshot(base)
        truth=[nxt]
        singles=[]
        for i in range(max(widths)+2):
            sync(); t=time.perf_counter()
            cache,pred,_=forward([truth[-1]],cache,False)
            sync(); singles.append(time.perf_counter()-t)
            truth.append(pred[-1])
        greedy.append(dict(context=context,median_seconds=statistics.median(singles),
                           p90_seconds=percentile(singles),samples=len(singles)))
        for width in widths:
            for mode in modes(width):
                for accepted in outcome_points(width):
                    block=list(truth[:width])
                    if accepted<width-1:
                        # Both 0 and 1 are valid for the supported Qwen vocabulary.
                        block[accepted+1]=1 if truth[accepted+1]==0 else 0
                    samples=[]; phase=defaultdict(list); exact=True
                    for _ in range(repeats):
                        trial,_=snapshot(base)
                        sync(); t=time.perf_counter()
                        trial,good,pred,_,m=verify_round(trial,block,forward,snapshot,mode)
                        sync(); samples.append(time.perf_counter()-t)
                        ok=(good==accepted+1 and block[:good]==truth[:good] and pred==truth[good])
                        for j in range(2):
                            trial,p,_=forward([pred],trial,False)
                            pred=p[-1]
                            ok=ok and pred==truth[good+j+1]
                        exact=exact and ok
                        for key,val in m.items():
                            phase[key].append(val)
                    rows.append(dict(context=context,width=width,mode=mode,accepted=accepted,
                                     exact=exact,median_seconds=statistics.median(samples),
                                     p90_seconds=percentile(samples),samples=len(samples),
                                     phases={key:statistics.median(vals) for key,vals in phase.items()}))
                    if emit:
                        emit(len(rows),total,rows[-1])
    return dict(rounds=rows,greedy=greedy,disabled=CostTable(dict(rounds=rows)).disabled)
