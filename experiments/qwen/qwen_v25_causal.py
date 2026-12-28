"""Causal multi-token prediction: anchor -> recurrent state -> previous prediction.

The teacher's future hidden states/logits are supervision only. Validation and
inference always roll out using the student's own predictions.
"""
from experiments.qwen.qwen_v24_direct import make_direct,coarse_kd


def make_causal(hidden_size,vocab_size,horizon,dim=192,layers=2,prefix_decay=.7):
    import torch
    from torch import nn
    # Reuse the matched direct reference's layer definitions and interfaces.
    base=make_direct(hidden_size,vocab_size,horizon,dim,layers,prefix_decay)
    class Causal(nn.Module):
        def __init__(self):
            super().__init__()
            self.horizon,self.vocab_size,self.oov=horizon,vocab_size,vocab_size
            self.deterministic=True
            for key in ("context","emb","anchor","positions","blocks","out","accept"):
                setattr(self,key,getattr(base,key))
            self.cell=nn.GRUCell(dim,dim)
            self.hidden_head=nn.Linear(dim,hidden_size,bias=False)
            self.register_buffer("prefix_weights",base.prefix_weights,persistent=False)

        def rollout(self,h,anchor,labels=None,teacher_ratio=0.,generator=None):
            state=self.context(h.float())
            previous=anchor
            logits=[];features=[];predictions=[]
            for j in range(self.horizon):
                state=self.cell(self.anchor(self.emb(previous))+self.positions[j],state)
                x=state
                for block in self.blocks:
                    x=x+block(x)
                scores=self.out(x)
                prediction=scores.argmax(-1)
                logits.append(scores);features.append(x);predictions.append(prediction)
                # Same-position label can affect only FUTURE positions.
                if labels is not None and teacher_ratio>0 and j+1<self.horizon:
                    use_teacher=torch.rand(previous.shape,device=previous.device,
                                           generator=generator)<teacher_ratio
                    previous=torch.where(use_teacher,labels[:,j],prediction)
                else:
                    previous=prediction
            return torch.stack(logits,1),torch.stack(features,1),torch.stack(predictions,1)

        def forward(self,h,anchor):
            logits,features,_=self.rollout(h,anchor)
            return logits,features

        def propose_batch(self,h,anchor,**kwargs):
            logits,features,ids=self.rollout(h,anchor)
            top=logits.topk(2,dim=-1).values
            prob=(top[...,0]-logits.logsumexp(-1)).exp()
            margin=(top[...,0]-top[...,1]).tanh()
            return ids,features,torch.stack((prob,margin),dim=-1)

        def hazards(self,features,aux):
            return self.accept(torch.cat((features,aux),dim=-1)).squeeze(-1)
        def survival(self,features,aux):
            return torch.sigmoid(self.hazards(features,aux)).cumprod(-1)
    return Causal()


def causal_loss(net,h,a,y,si,sp,future_h,temperature,kd_weight,hidden_weight,
                teacher_ratio,generator=None):
    import torch.nn.functional as F
    logits,features,_=net.rollout(h,a,y,teacher_ratio,generator)
    hard=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
    soft=coarse_kd(logits,si,sp,temperature)
    # Direction, not scale, of the aligned final teacher hidden state.
    hidden=1-F.cosine_similarity(net.hidden_head(features).float(),future_h.float(),dim=-1)
    w=net.prefix_weights
    def avg(x):return (x*w).sum()/(len(y)*w.sum())
    ce,kd,hs=avg(hard),avg(soft),avg(hidden)
    total=(1-kd_weight)*ce+kd_weight*temperature**2*kd+hidden_weight*hs
    return total,ce.detach(),kd.detach(),hs.detach()
