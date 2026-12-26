"""JPEG-inspired block spectral linear algebra for the *draft* network.

The frozen representation stores int8 DCT coefficients and FP32 per-tile
scales. A reduced floating-point spectral matrix is cached for matmul; no
dense spatial matrix is reconstructed at inference. This is not a JPEG
bitstream, a native integer GEMM, or compression of the exact Qwen verifier.
"""
import math
from dataclasses import dataclass


def dct_rows(block,rank):
    """Orthonormal DCT-II basis rows, from low to high frequency."""
    if block<1 or not 1<=rank<=block:
        raise ValueError("invalid DCT block/rank")
    return [[math.sqrt((1 if k==0 else 2)/block)*
             math.cos(math.pi*(j+.5)*k/block) for j in range(block)]
            for k in range(rank)]


@dataclass(frozen=True)
class SpectralConfig:
    block:int=8
    rank:int=4
    head_output_rank:int=0  # 0 = full output rank; token IDs have no spatial topology.
    bits:int=8
    frequency_penalty:float=1.

    def __post_init__(self):
        if (self.block<2 or not 1<=self.rank<=self.block or
                not 0<=self.head_output_rank<=self.block or not 2<=self.bits<=8 or
                not math.isfinite(self.frequency_penalty) or self.frequency_penalty<0):
            raise ValueError("invalid DCT block/rank, quantization bits or frequency penalty")


def layout(in_features,out_features,block,rank_in,rank_out):
    if min(in_features,out_features)<1 or not 1<=rank_in<=block or not 1<=rank_out<=block:
        raise ValueError("invalid spectral matrix dimensions")
    ni=(in_features+block-1)//block
    no=(out_features+block-1)//block
    return dict(in_blocks=ni,out_blocks=no,in_pad=ni*block-in_features,
                out_pad=no*block-out_features,dense_elements=in_features*out_features,
                spectral_elements=ni*no*rank_in*rank_out,scale_elements=ni*no)


def make_spectral_linear(in_features,out_features,block,rank_in,rank_out,bits=8,
                         frequency_penalty=1.,bias=True,frozen=False,persist_basis=False):
    import torch
    from torch import nn
    import torch.nn.functional as F
    dims=layout(in_features,out_features,block,rank_in,rank_out)
    SpectralConfig(block,rank_in,rank_out,bits,frequency_penalty)
    ni,no=dims["in_blocks"],dims["out_blocks"]
    shape=(no,ni,rank_out,rank_in)

    class SpectralLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features=in_features
            self.out_features=out_features
            self.block=block
            self.rank_in=rank_in
            self.rank_out=rank_out
            self.qmax=(1<<(bits-1))-1
            self.frozen=frozen
            self.persist_basis=persist_basis
            self.register_buffer("input_basis",torch.tensor(dct_rows(block,rank_in),dtype=torch.float32),persistent=persist_basis)
            self.register_buffer("output_basis",torch.tensor(dct_rows(block,rank_out),dtype=torch.float32),persistent=persist_basis)
            freq=1.+frequency_penalty*(torch.arange(rank_out)[:,None]+torch.arange(rank_in)[None,:]).float()/max(1,2*(block-1))
            self.register_buffer("frequency_table",freq,persistent=persist_basis)
            self.register_buffer("packed",None,persistent=False)
            if frozen:
                self.register_buffer("codes",torch.zeros(shape,dtype=torch.int8))
                self.register_buffer("scales",torch.ones((no,ni,1,1)))
            else:
                self.coefficients=nn.Parameter(torch.zeros(shape))
            if bias:
                self.bias=nn.Parameter(torch.zeros(out_features))
            else:
                self.register_parameter("bias",None)

        def project_dense(self,weight):
            if self.frozen:
                raise RuntimeError("projection requires trainable spectral coefficients")
            if tuple(weight.shape)!=(out_features,in_features):
                raise ValueError("weight shape mismatch")
            padded=F.pad(weight,(0,dims["in_pad"],0,dims["out_pad"]))
            tiles=padded.reshape(no,block,ni,block).permute(0,2,1,3)
            # F[g,h] = C_out W[g,h] C_in^T.
            return torch.einsum("ab,ghbc,dc->ghad",self.output_basis,tiles,self.input_basis)

        def quantize(self,coefficients):
            # Frequency weighted symmetric, tile-local quantization.
            normalized=coefficients/self.frequency_table
            scale=(normalized.detach().abs().amax(dim=(-2,-1),keepdim=True)/self.qmax).clamp_min(1e-8)
            codes=(normalized/scale).round().clamp(-self.qmax,self.qmax).to(torch.int8)
            return codes,scale

        def dequantize(self,codes,scales):
            return codes.to(scales.dtype)*scales*self.frequency_table

        def pack(self,coefficients):
            return coefficients.permute(0,2,1,3).reshape(no*rank_out,ni*rank_in).contiguous()

        def refresh(self):
            if not self.frozen:
                raise RuntimeError("refresh requires a frozen spectral layer")
            self.packed=self.pack(self.dequantize(self.codes,self.scales)).detach()

        @torch.no_grad()
        def freeze(self):
            if not self.frozen:
                codes,scales=self.quantize(self.coefficients)
                del self.coefficients
                self.register_buffer("codes",codes)
                self.register_buffer("scales",scales)
                self.frozen=True
            self.refresh()
            return self

        def forward(self,x):
            if x.shape[-1]!=in_features:
                raise ValueError("spectral input width mismatch")
            if self.frozen:
                if self.packed is None:
                    self.refresh()
                reduced=self.packed
            else:
                codes,scale=self.quantize(self.coefficients)
                dequant=self.dequantize(codes,scale)
                # Straight-through gradient; the forward uses quantized values.
                reduced=self.pack(dequant+(self.coefficients-self.coefficients.detach()))
            if dims["in_pad"]:
                x=F.pad(x,(0,dims["in_pad"]))
            # Transform each input block, multiply in reduced frequency
            # coordinates across all blocks, and inverse-transform output.
            z=F.linear(x.reshape(*x.shape[:-1],ni,block),self.input_basis)
            z=z.reshape(*x.shape[:-1],ni*rank_in)
            y=F.linear(z,reduced).reshape(*x.shape[:-1],no,rank_out)
            y=F.linear(y,self.output_basis.transpose(0,1))
            y=y.reshape(*x.shape[:-1],no*block)[...,:out_features]
            return y if self.bias is None else y+self.bias

        def report(self):
            # Basis and cached floating spectral matrix are runtime data,
            # not serialized. int4/int6 codes still occupy one byte each.
            payload=dims["spectral_elements"]+4*dims["scale_elements"]
            basis_bytes=4*(block*(rank_in+rank_out)+rank_in*rank_out)
            encoded=payload+(basis_bytes if self.persist_basis else 0)
            result=dict(**dims,rank_in=rank_in,rank_out=rank_out,block=block,bits=bits,
                dense_weight_bytes=4*dims["dense_elements"],encoded_weight_bytes=encoded,
                encoded_weight_ratio=encoded/(4*dims["dense_elements"]),
                packed_compute_bytes=4*dims["spectral_elements"],
                runtime_weight_bytes=payload+4*dims["spectral_elements"]+basis_bytes,
                basis_bytes=basis_bytes,basis_checkpoint_bytes=basis_bytes if self.persist_basis else 0,
                bias_elements=out_features if self.bias is not None else 0)
            if hasattr(self,"initial_projection_diagnostics"):
                result["initial_projection_diagnostics"]=self.initial_projection_diagnostics
            if hasattr(self,"basis_diagnostics"):
                result["basis_diagnostics"]=self.basis_diagnostics
            return result

    return SpectralLinear()


def replace_linear(linear,config,rank_out,frozen=False,initialize=True,basis=None,persist_basis=False):
    import torch
    layer=make_spectral_linear(linear.in_features,linear.out_features,config.block,
        config.rank,rank_out,config.bits,config.frequency_penalty,
        bias=linear.bias is not None,frozen=frozen and not initialize,
        persist_basis=persist_basis).to(linear.weight.device)
    if basis is not None:
        if not persist_basis:
            raise ValueError("Non-default bases must be persisted")
        with torch.no_grad():
            bi,bo,table,diagnostics=basis
            layer.input_basis.copy_(bi)
            layer.output_basis.copy_(bo)
            layer.frequency_table.copy_(table)
            layer.basis_diagnostics=diagnostics
    if initialize:
        with torch.no_grad():
            original=linear.weight.detach().float()
            layer.coefficients.copy_(layer.project_dense(original))
            energy=float(original.square().sum())
            retained=float(layer.coefficients.square().sum())
            codes,scales=layer.quantize(layer.coefficients)
            quant_error=float((layer.coefficients-layer.dequantize(codes,scales)).square().sum())
            # Parseval in padded block space; not a claim about actual
            # output quality or the unpadded reconstructed weight norm.
            layer.initial_projection_diagnostics=dict(
                retained_energy_fraction=retained/energy if energy else 1.,
                padded_relative_frobenius_error=math.sqrt(max(0.,energy-retained+quant_error)/energy) if energy else 0.)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias.detach().float())
        if frozen:
            layer.freeze()
    return layer


def spectralize(net,config,frozen=False,initialize=True):
    """Replace only the context projection and vocabulary projection.
    Leave the Transformer, token embedding, posterior and verifier unchanged.
    """
    net.context[1]=replace_linear(net.context[1],config,config.rank,frozen,initialize)
    # Token rows are categorical, not pixels. Retain all output frequencies
    # by default; input-side compression is still real and quantized.
    net.out=replace_linear(net.out,config,config.head_output_rank or config.block,frozen,initialize)
    return net


def freeze_spectral(net):
    net.context[1].freeze()
    net.out.freeze()
    return net


def refresh_spectral(net):
    net.context[1].refresh()
    net.out.refresh()
    return net


def compression_report(net):
    layers={"context":net.context[1].report(),"vocabulary":net.out.report()}
    totals={k:sum(x[k] for x in layers.values()) for k in
            ("dense_elements","spectral_elements","dense_weight_bytes","encoded_weight_bytes",
             "packed_compute_bytes","runtime_weight_bytes")}
    totals["encoded_weight_ratio"]=totals["encoded_weight_bytes"]/totals["dense_weight_bytes"]
    return dict(layers=layers,totals=totals)
