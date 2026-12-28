"""One-dimensional cellular neural network (CeNN) for block denoising.

Cells correspond to future-token positions. Each has a vector state; its
inputs and feedback are group-wise shared radius-one templates. The feedback
row L1 norm is explicitly bounded, making the ideal fixed-input Euler map
contractive for 0 < dt <= 1 and 0 <= rho < 1 (in the infinity norm).
The cell output is the conventional piecewise-linear saturating activation.
"""
import math
from experiments.qwen.qwen_v21_latent import make_model


def validate_cenn(dim,groups,steps,dt,rho):
    if (dim<1 or groups<1 or dim%groups or steps<1 or
            not math.isfinite(dt) or not 0<dt<=1 or
            not math.isfinite(rho) or not 0<rho<1):
        raise ValueError("CeNN needs positive dimensions, groups dividing dim, steps >= 1, 0 < dt <= 1, 0 < rho < 1")


def contraction_bound(dt,rho):
    """Upper bound for ||F(x)-F(x')||_inf at fixed input in real arithmetic."""
    return 1-dt+dt*rho


def make_cellular_denoiser(dim,groups=8,steps=3,dt=.8,rho=.9):
    validate_cenn(dim,groups,steps,dt,rho)
    import torch
    from torch import nn
    import torch.nn.functional as F

    class CellularDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.steps=steps
            self.dt=dt
            self.rho=rho
            self.groups=groups
            self.feedback=nn.Parameter(torch.empty(dim,dim//groups,3))
            self.control=nn.Conv1d(dim,dim,3,padding=1,groups=groups)
            self.bias=nn.Parameter(torch.zeros(1,dim,1))
            self.norm=nn.LayerNorm(dim)
            nn.init.normal_(self.feedback,std=.015)

        def bounded_feedback(self):
            # Each receiving channel has a bounded absolute sum across
            # all its input channels and all spatial stencil positions.
            norm=self.feedback.abs().sum((1,2),keepdim=True)
            return self.feedback / (norm/self.rho).clamp_min(1.)

        def evolve(self,u,x=None):
            # u, x: [batch, channels, cells]. Zero padding: no wraparound.
            # B*u includes an identity centre tap. Input is fixed across
            # time; compute the drive and normalized A only once.
            drive=u+self.control(u)+self.bias
            a=self.bounded_feedback()
            if x is None:
                x=u
            for _ in range(self.steps):
                y=x.clamp(-1.,1.)
                feedback=F.conv1d(y,a,padding=1,groups=self.groups)
                x=(1.-self.dt)*x+self.dt*(drive+feedback)
            return x

        def forward(self,u):
            x=self.evolve(u.transpose(1,2).contiguous())
            return self.norm(x.clamp(-1.,1.).transpose(1,2))

    return CellularDenoiser()


def make_cenn_model(hidden_size,vocab_size,horizon,dim=128,zdim=32,layers=2,
                    deterministic=False,cenn_groups=8,cenn_steps=3,cenn_dt=.8,
                    cenn_rho=.9):
    """Same prior, posterior, train loss, output head and hazards as V21."""
    return make_model(hidden_size,vocab_size,horizon,dim,zdim,layers,
        deterministic=deterministic,
        denoiser_factory=lambda d:make_cellular_denoiser(
            d,cenn_groups,cenn_steps,cenn_dt,cenn_rho))
