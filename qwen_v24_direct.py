"""V24.2: parallel direct multi-token heads and coarse teacher-logit KD."""
import math


def make_direct(hidden_size,vocab_size,horizon,dim=192,layers=2,prefix_decay=.7):
    import torch
    from torch import nn
    if min(hidden_size,vocab_size,horizon,dim,layers)<1 or dim<8 or not 0<prefix_decay<=1:
        raise ValueError("invalid direct drafter dimensions")

    class Direct(nn.Module):
        def __init__(self):
            super().__init__()
            self.horizon,self.vocab_size,self.oov=horizon,vocab_size,vocab_size
            self.deterministic=True
            self.context=nn.Sequential(nn.LayerNorm(hidden_size),nn.Linear(hidden_size,dim),nn.GELU())
            self.emb=nn.Embedding(vocab_size+1,dim)
            self.anchor=nn.Linear(dim,dim)
            self.positions=nn.Parameter(torch.randn(horizon,dim)*.02)
            self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(dim),
                nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim)) for _ in range(layers))
            self.out=nn.Linear(dim,vocab_size+1,bias=False)
            self.accept=nn.Sequential(nn.Linear(dim+2,dim//2),nn.GELU(),nn.Linear(dim//2,1))
            self.register_buffer("prefix_weights",prefix_decay**torch.arange(horizon).float(),persistent=False)

        def forward(self,h,anchor):
            x=self.context(h.float())[:,None,:]+self.anchor(self.emb(anchor))[:,None,:]+self.positions[None]
            for block in self.blocks:
                x=x+block(x)
            return self.out(x),x

        def propose_batch(self,h,anchor,**kwargs):
            logits,features=self(h,anchor)
            top=logits.topk(2,dim=-1)
            prob=(top.values[...,0]-logits.logsumexp(-1)).exp()
            margin=(top.values[...,0]-top.values[...,1]).tanh()
            return top.indices[...,0],features,torch.stack((prob,margin),dim=-1)

        def hazards(self,features,aux):
            return self.accept(torch.cat((features,aux),dim=-1)).squeeze(-1)

        def survival(self,features,aux):
            return torch.sigmoid(self.hazards(features,aux)).cumprod(-1)
    return Direct()


def coarse_kd(logits,teacher_ids,teacher_probs,temperature):
    """Distillation to selected in-shortlist teacher classes + one residual
    class containing ALL other outcomes. No renormalization of top-k mass.
    teacher_ids=-1 masks teacher top-k classes absent from the student vocabulary.
    All selected IDs are distinct. Omitted/OOV teacher mass is in the residual.
    """
    import torch
    import torch.nn.functional as F
    logp=F.log_softmax(logits.float()/temperature,dim=-1)
    mask=teacher_ids>=0
    selected=logp.gather(-1,teacher_ids.clamp_min(0))
    p=torch.where(mask,teacher_probs.float(),0.)
    student_selected=torch.where(mask,selected.exp(),0.)
    residual=(1.-p.sum(-1)).clamp(0.,1.)
    # Clamp only numerical rounding at p=1, not the top-k targets.
    student_residual=(1.-student_selected.sum(-1)).clamp_min(1e-8)
    return -(p*selected).sum(-1)-residual*student_residual.log()


def loss(net,h,a,y,soft_ids,soft_probs,temperature,alpha):
    import torch.nn.functional as F
    logits,_=net(h,a)
    ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
    kd=coarse_kd(logits,soft_ids,soft_probs,temperature)
    weights=net.prefix_weights
    hard=(ce*weights).sum()/(len(y)*weights.sum())
    soft=(kd*weights).sum()/(len(y)*weights.sum())
    return (1-alpha)*hard+alpha*temperature**2*soft,hard.detach(),soft.detach()
