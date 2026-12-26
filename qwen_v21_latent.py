"""V21 conditional variational masked-block denoiser and acceptance estimator.

The posterior sees teacher futures only during training. Inference draws from
the context-conditioned prior; target greedy verification remains independent.
No claim of a calibrated uncertainty guarantee is made.
"""
import math
import random
from collections import Counter
from dataclasses import dataclass

# Fixed, disjoint teacher prompt pool; do not train on benchmark questions.
TOPICS = [
    "water filtration", "electric motors", "plate tectonics", "sorting algorithms",
    "urban gardens", "library catalogues", "acoustic insulation", "weather stations",
    "thermodynamics", "electric bicycles", "circuit breakers", "railway signalling",
    "public libraries", "sustainable packaging", "marine navigation", "telescope optics",
    "renewable heating", "numerical integration", "document formats", "network routing",
    "probability puzzles", "soil conservation", "ceramic manufacturing", "music notation",
    "postal logistics", "plant transpiration", "bridge design", "warehouse automation",
    "digital photography", "spreadsheet formulas", "robot grippers", "operating systems",
]
TEMPLATES = [
    "Explain {} to an undergraduate using a worked example.",
    "Write an article about {} with practical details.",
    "Describe the main design tradeoffs of {} in plain language.",
    "Give a step-by-step tutorial about {}.",
    "Write a dialogue in which two colleagues discuss {}.",
    "Compare three approaches to {} and explain where they work.",
    "Prepare structured notes on {} for a technical training course.",
    "Develop a simple quantitative example involving {}.",
]


def prompt_splits(seed):
    rng=random.Random(seed)
    topics=list(TOPICS)
    rng.shuffle(topics)
    n=len(topics)
    groups=dict(train=topics[:int(.7*n)], calibration=topics[int(.7*n):int(.85*n)],
                validation=topics[int(.85*n):])
    result={}
    for name,group in groups.items():
        prompts=[(t.format(topic),True) for topic in group for t in TEMPLATES]
        prompts += [(topic.capitalize()+" is",False) for topic in group]
        rng.shuffle(prompts)
        result[name]=prompts
    return result


def aligned_windows(tokens, horizon, stride=1):
    """The anchor at i is target-known, labels are y[i+1:i+1+horizon]."""
    return [(i,tokens[i],tokens[i+1:i+1+horizon])
            for i in range(0,max(0,len(tokens)-horizon),stride)]


def shortlist(train_futures, train_anchors, limit):
    counts=Counter(train_anchors)
    for row in train_futures:
        counts.update(row)
    return [t for t,_ in counts.most_common(limit)]


def prefix_length(candidate, reference):
    n=0
    for a,b in zip(candidate,reference):
        if a!=b:
            break
        n+=1
    return n


@dataclass
class Proposal:
    tokens:list
    survival:list
    forced:bool=False
    predicted_gain:float=0.


def best_prefix(tokens,survival,min_draft,cap,query_ratio,observed_cost=None,risk_weight=.10):
    """Max expected commits / estimated full cost; no oracle tokens used."""
    if len(tokens)!=len(survival):
        raise ValueError("draft/survival size mismatch")
    best=Proposal([],[])
    expectation=0.
    second_moment=0.
    previous=1.
    for j,(token,prob) in enumerate(zip(tokens[:cap],survival[:cap]),1):
        if not math.isfinite(prob):
            break
        prob=min(previous,max(0.,prob))
        previous=prob
        expectation+=prob
        second_moment+=(2*j-1)*prob
        if j<min_draft:
            continue
        # A failed prefix incurs replay. This analytic cost prior is
        # conservative, estimated, and refreshed with actual round costs.
        cost=1.30+.055*j+(1.-prob)+query_ratio
        if observed_cost is not None:
            cost=max(cost,.85*observed_cost)
        # For a nonnegative integer prefix length A, E[A^2] =
        # sum_j (2j-1) P(A>=j). Penalize predicted prefix variance.
        std=math.sqrt(max(0.,second_moment-expectation**2))
        gain=(1.+expectation-risk_weight*std)/max(cost,1e-12)
        if gain>best.predicted_gain:
            prefix=[min(1.,max(0.,float(x))) for x in survival[:j]]
            for i in range(1,len(prefix)):
                prefix[i]=min(prefix[i],prefix[i-1])
            best=Proposal(tokens[:j],prefix,False,gain)
    return best


class LatentProducer:
    """Budget-aware query cadence and prefix choice; model is injected."""
    def __init__(self,predict,horizon,clock,query_interval=8,min_gain=1.05,explore=1,risk_weight=.10):
        self.predict=predict
        self.horizon=horizon
        self.clock=clock
        self.query_interval=query_interval
        self.min_gain=min_gain
        self.explore_left=explore
        self.risk_weight=risk_weight
        self.retry_at=0
        self.query_reserve=.5
        self.queries=0

    def ready(self,position):
        return position>=self.retry_at

    def propose(self,nxt,cap,greedy_cost,gate,position,eos,min_draft):
        start=self.clock()
        candidates=self.predict(nxt)
        elapsed=self.clock()-start
        ratio=elapsed/max(greedy_cost,1e-12)
        self.query_reserve=max(.15,.75*self.query_reserve+.25*ratio)
        self.queries+=1
        self.retry_at=position+self.query_interval
        best=Proposal([],[])
        for tokens,survival in candidates:
            # Unknown shortlist tokens terminate a candidate; never emit
            # them as target IDs. EOS truncates the block.
            size=min(cap,len(tokens),len(survival))
            for j,token in enumerate(tokens[:size]):
                if token is None:
                    size=j
                    break
                if token in eos:
                    size=j+1
                    break
            p=best_prefix(tokens[:size],survival[:size],min_draft,cap,ratio,gate.cost_ratio,self.risk_weight)
            if p.predicted_gain>best.predicted_gain:
                best=p
        if len(best.tokens)>=min_draft and best.predicted_gain>=self.min_gain:
            return best
        if len(best.tokens)>=min_draft and self.explore_left>0:
            # A bounded cold probe tests calibration on this request.
            best.tokens=best.tokens[:min_draft]
            best.survival=best.survival[:min_draft]
            best.forced=True
            return best
        return Proposal([],[])

    def selected(self):
        # Even a high-scoring first selection consumes the cold allowance;
        # it must not fund repeated unprofitable probes.
        self.explore_left=max(0,self.explore_left-1)

    def observe(self,profitable,position):
        if profitable:
            self.retry_at=position
        else:
            self.retry_at=max(self.retry_at,position+self.query_interval)


def make_model(hidden_size,vocab_size,horizon,dim=128,zdim=32,layers=2,
               deterministic=False,denoiser_factory=None,prefix_decay=1.):
    """Create the PyTorch module lazily, allowing controller-only CPU tests."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    if not math.isfinite(prefix_decay) or not 0<prefix_decay<=1:
        raise ValueError("prefix_decay must be in (0,1]")

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.horizon=horizon
            self.vocab_size=vocab_size
            self.oov=vocab_size
            self.mask=vocab_size+1
            self.deterministic=deterministic
            self.emb=nn.Embedding(vocab_size+2,dim)
            self.context=nn.Sequential(nn.LayerNorm(hidden_size),nn.Linear(hidden_size,dim),nn.GELU())
            self.anchor=nn.Linear(dim,dim)
            self.prior=nn.Linear(dim,2*zdim)
            self.posterior=nn.Sequential(nn.Linear(2*dim,dim),nn.GELU(),nn.Linear(dim,2*zdim))
            self.latent=nn.Linear(zdim,dim,bias=False)
            self.positions=nn.Parameter(torch.randn(horizon,dim)*.02)
            self.noise_level=nn.Linear(1,dim)
            self.denoiser=(denoiser_factory(dim) if denoiser_factory is not None else
                nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(dim,4,dim*2,dropout=0.,batch_first=True),
                    layers))
            self.out=nn.Linear(dim,vocab_size+1,bias=False)
            self.accept=nn.Sequential(nn.Linear(dim+2,dim//2),nn.GELU(),nn.Linear(dim//2,1))
            nn.init.normal_(self.emb.weight,std=.02)
            nn.init.normal_(self.out.weight,std=.02)

        def condition(self,h,anchor):
            return self.context(h.float())+self.anchor(self.emb(anchor))

        @staticmethod
        def gaussian(params):
            mu,lv=params.chunk(2,dim=-1)
            return mu,lv.clamp(-6.,4.)

        def prior_params(self,c):
            mu,lv=self.gaussian(self.prior(c))
            if self.deterministic:
                mu=torch.zeros_like(mu)
                lv=torch.zeros_like(lv)
            return mu,lv

        def decode(self,c,z,noisy,rate):
            x=self.emb(noisy)+self.positions[None]+c[:,None]+self.latent(z)[:,None]
            x=x+self.noise_level(rate[:,None])[:,None]
            h=self.denoiser(x)
            return self.out(h),h

        def all_masked(self,c,z):
            b=c.shape[0]
            x=torch.full((b,horizon),self.mask,device=c.device,dtype=torch.long)
            rate=torch.ones(b,device=c.device)
            return self.decode(c,z,x,rate)

        def train_loss(self,h,anchor,future,beta,prior_weight):
            c=self.condition(h,anchor)
            pm,pl=self.prior_params(c)
            if self.deterministic:
                z=pm
                kl=pm.new_zeros(())
            else:
                qm,ql=self.gaussian(self.posterior(torch.cat((c,self.emb(future).mean(1)),dim=-1)))
                z=qm+torch.randn_like(qm)*torch.exp(.5*ql)
                kl=.5*(pl-ql+(ql.exp()+(qm-pm).square())/pl.exp()-1).sum(-1).mean()
            # Discrete absorbing-mask corruption with variable denoising
            # rates, and a substantial all-mask training component.
            b=future.shape[0]
            rate=(torch.randint(1,5,(b,),device=future.device).float()/4)
            rate=torch.where(torch.rand(b,device=future.device)<.45,torch.ones_like(rate),rate)
            mask=torch.rand(future.shape,device=future.device)<rate[:,None]
            mask[:,0]=True
            noisy=torch.where(mask,self.mask,future)
            logits,_=self.decode(c,z,noisy,rate)
            target=torch.where(mask,future,-100)
            weights=prefix_decay**torch.arange(horizon,device=future.device,dtype=torch.float32)
            def weighted_ce(values,labels):
                if prefix_decay==1.:
                    return F.cross_entropy(values.reshape(-1,self.vocab_size+1),labels.reshape(-1))
                raw=F.cross_entropy(values.reshape(-1,self.vocab_size+1),labels.reshape(-1),reduction="none").reshape_as(labels)
                return (raw*weights).sum()/((labels!=-100)*weights).sum().clamp_min(1e-8)
            denoise=weighted_ce(logits,target)
            # Directly supervise the inference-time conditional prior mean,
            # preventing a posterior-only training/inference mismatch.
            prior_logits,_=self.all_masked(c,pm)
            prior_ce=weighted_ce(prior_logits,future)
            return denoise+prior_weight*prior_ce+beta*kl, (denoise.detach(),prior_ce.detach(),kl.detach())

        def propose_batch(self,h,anchor,sample=False,mean_first=False,steps=1):
            c=self.condition(h,anchor)
            mu,lv=self.prior_params(c)
            z=mu if not sample or self.deterministic else mu+torch.randn_like(mu)*torch.exp(.5*lv)
            if sample and mean_first:
                z=torch.cat((mu[:1],z[1:]),dim=0)
            logits,features=self.all_masked(c,z)
            def predictions(logits):
                top=logits.topk(2,dim=-1)
                prob=(top.values[...,0]-logits.logsumexp(-1)).exp()
                margin=(top.values[...,0]-top.values[...,1]).tanh()
                return top.indices[...,0],torch.stack((prob,margin),dim=-1)
            ids,aux=predictions(logits)
            if steps==2 and horizon>1:
                # Reveal the most confident half, then reconstruct the
                # remaining mask positions in one additional parallel pass.
                keep=torch.zeros_like(ids,dtype=torch.bool)
                indices=aux[...,0].topk(horizon//2,dim=-1).indices
                keep.scatter_(1,indices,True)
                noisy=torch.where(keep,ids,self.mask)
                rate=(~keep).float().mean(-1)
                logits2,features2=self.decode(c,z,noisy,rate)
                ids2,aux2=predictions(logits2)
                ids=torch.where(keep,ids,ids2)
                features=torch.where(keep[...,None],features,features2)
                aux=torch.where(keep[...,None],aux,aux2)
            elif steps!=1:
                raise ValueError("denoising supports one or two passes")
            return ids,features,aux

        def hazards(self,features,aux):
            return self.accept(torch.cat((features,aux),dim=-1)).squeeze(-1)

        def survival(self,features,aux):
            return torch.sigmoid(self.hazards(features,aux)).cumprod(-1)

    if vocab_size<2 or horizon<1 or zdim<1 or dim<8 or dim%4 or layers<1:
        raise ValueError("invalid latent model dimensions")
    return Model()
