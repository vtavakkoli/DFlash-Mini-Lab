"""V26 prefix-survival training, optional frozen teacher vocabulary head."""
from experiments.qwen.qwen_v24_direct import make_direct,coarse_kd


def teacher_rows(model,vocab,device):
    import torch
    layer=model.get_output_embeddings()
    if layer is None or not hasattr(layer,"weight"):raise ValueError("target has no accessible LM head")
    ids=torch.tensor(vocab,device=layer.weight.device,dtype=torch.long)
    weight=layer.weight.detach().index_select(0,ids).to(device=device,dtype=torch.float32)
    bias=getattr(layer,"bias",None)
    bias=bias.detach().index_select(0,ids).to(device=device,dtype=torch.float32) if bias is not None else None
    return weight,bias


def make_prefix(hidden_size,vocab_size,horizon,dim=192,layers=2,prefix_decay=.7,teacher=None):
    import torch
    from torch import nn
    import torch.nn.functional as F
    base=make_direct(hidden_size,vocab_size,horizon,dim,layers,prefix_decay)
    class Prefix(nn.Module):
        def __init__(self):
            super().__init__()
            self.horizon,self.vocab_size,self.oov=horizon,vocab_size,vocab_size
            self.deterministic=True
            for key in ("context","emb","anchor","positions","blocks","out","accept"):
                setattr(self,key,getattr(base,key))
            self.cell=nn.GRUCell(dim,dim)
            self.hidden_head=nn.Linear(dim,hidden_size,bias=False)
            self.shared=teacher is not None
            if self.shared:
                weight,bias=teacher
                if tuple(weight.shape)!=(vocab_size,hidden_size):raise ValueError("teacher LM head shape mismatch")
                del self.out
                self.register_buffer("teacher_weight",weight.detach(),persistent=False)
                self.register_buffer("teacher_bias",bias.detach() if bias is not None else None,persistent=False)
                self.oov_head=nn.Linear(dim,1)
            # Cheap context gate predicts conditional survival before rollout.
            self.gate=nn.Linear(hidden_size,horizon)
            self.gate_anchor=nn.Embedding(vocab_size+1,horizon)
            nn.init.zeros_(self.gate_anchor.weight)
            self.register_buffer("prefix_weights",base.prefix_weights,persistent=False)
        def scores(self,x):
            if not self.shared:return self.out(x)
            h=self.hidden_head(x)
            return torch.cat((F.linear(h,self.teacher_weight,self.teacher_bias),self.oov_head(x)),dim=-1)
        def rollout(self,h,anchor,labels=None,teacher_ratio=0.,generator=None,steps=None):
            state=self.context(h.float());previous=anchor
            n=self.horizon if steps is None else min(self.horizon,int(steps))
            if n<1:raise ValueError("empty rollout")
            logits=[];features=[];predictions=[]
            for j in range(n):
                state=self.cell(self.anchor(self.emb(previous))+self.positions[j],state)
                x=state
                for block in self.blocks:x=x+block(x)
                scores=self.scores(x);prediction=scores.argmax(-1)
                logits.append(scores);features.append(x);predictions.append(prediction)
                # Full-prefix teacher forcing or fully free-running: no hidden
                # ground-truth inputs in inference or the free-running loss.
                if labels is not None and teacher_ratio==1.:previous=labels[:,j]
                elif labels is not None and teacher_ratio>0.:
                    use_teacher=torch.rand(previous.shape,device=previous.device,generator=generator)<teacher_ratio
                    previous=torch.where(use_teacher,labels[:,j],prediction)
                else:previous=prediction
            return torch.stack(logits,1),torch.stack(features,1),torch.stack(predictions,1)
        def forward(self,h,anchor):return self.rollout(h,anchor)[:2]
        def propose_batch(self,h,anchor,horizon=None,**kw):
            logits,f,ids=self.rollout(h,anchor,steps=horizon)
            return ids,f,auxiliary(logits)
        def hazards(self,features,aux):
            return self.accept(torch.cat((features,aux),dim=-1)).squeeze(-1)
        def survival(self,features,aux):return torch.sigmoid(self.hazards(features,aux)).cumprod(-1)
        def gate_logits(self,h,anchor):
            return self.gate(F.layer_norm(h.float(),(hidden_size,)))+self.gate_anchor(anchor)
        def gate_survival(self,h,anchor):return torch.sigmoid(self.gate_logits(h,anchor)).cumprod(-1)
    return Prefix()


def auxiliary(logits):
    import torch
    top=logits.topk(2,dim=-1).values
    prob=(top[...,0]-logits.logsumexp(-1)).exp()
    return torch.stack((prob,(top[...,0]-top[...,1]).tanh()),dim=-1)


def at_risk_mask(pred,y,oov):
    """Include the first error; exclude the suffix after the first error."""
    import torch
    same=(pred==y)&(y!=oov)&(pred!=oov)
    prefix=same.long().cumprod(-1).bool()
    risk=torch.cat((torch.ones_like(prefix[:,:1]),prefix[:,:-1]),dim=-1)
    return risk,prefix,same


def prefix_loss(net,h,a,y,si,sp,future_h,temperature,kd_weight,hidden_weight,
                free_weight=.5,survival_weight=.5):
    """Forced trajectory supplies coherent labels at every position; on-policy
    trajectory supervises only positions reached before/at the first mismatch.
    Differentiable survival surrogate uses true-token softmax probabilities
    along the teacher-forced trajectory. OOV is not a correct target token.
    """
    import torch
    import torch.nn.functional as F
    forced,ff,_=net.rollout(h,a,y,1.)
    free,xf,pred=net.rollout(h,a)
    risk,_,_=at_risk_mask(pred,y,net.oov)
    w=net.prefix_weights
    def terms(logits,x,mask):
        ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
        kd=coarse_kd(logits,si,sp,temperature)
        hh=1-F.cosine_similarity(net.hidden_head(x).float(),future_h.float(),dim=-1)
        weight=w*mask.float()
        def avg(v):return (v*weight).sum()/weight.sum().clamp_min(1.)
        return torch.stack((avg(ce),avg(kd),avg(hh)))
    metrics=(1-free_weight)*terms(forced,ff,torch.ones_like(risk))+free_weight*terms(free,xf,risk)
    p=forced.float().log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1).exp()
    survival=(p*(y!=net.oov)).cumprod(-1)
    # Normalize by horizon; minimizing 1-E[A]/H rewards all valid prefixes.
    soft_prefix=survival.sum(-1).mean()
    ce,kd,hh=metrics
    total=(1-kd_weight)*ce+kd_weight*temperature**2*kd+hidden_weight*hh+survival_weight*(1-soft_prefix/net.horizon)
    return total,dict(ce=ce.detach(),kd=kd.detach(),hidden=hh.detach(),soft_prefix=soft_prefix.detach(),
                      free_at_risk=risk.float().mean().detach())
