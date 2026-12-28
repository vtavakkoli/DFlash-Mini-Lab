"""V23.4: individual top-K coefficients per DCT tile.

Training uses differentiable sparse COO times dense in frequency coordinates
with fixed top-K support and quantization-aware coefficient gradients. Frozen
inference uses PyTorch sparse CSR (cuSPARSE on CUDA where supported), with an
explicit COO fallback in auto mode. Never reconstructs the spatial weight
matrix. Compact encoded indices and the expanded sparse runtime index cache
are both included in accounting.
"""
import math
from experiments.qwen.qwen_v23_spectral import dct_rows,layout


def index_storage_bytes(block):
    if not 2<=block<=32:
        raise ValueError("V23.4 supports spectral tiles from 2 through 32")
    return 1 if block<=16 else 2


def topk_indices(values,k):
    """Reference deterministic selector for tests and mathematical accounting."""
    if not 1<=k<=len(values):
        raise ValueError("invalid coefficient budget")
    return sorted(sorted(range(len(values)),key=lambda i:(-abs(values[i]),i))[:k])


def make_sparse_linear(in_features,out_features,block,rank_in,rank_out,bits=8,
                       frequency_penalty=1.,bias=True,frozen=False,backend="auto"):
    import torch
    from torch import nn
    import torch.nn.functional as F
    dims=layout(in_features,out_features,block,rank_in,rank_out)
    ibytes=index_storage_bytes(block)
    if not 2<=bits<=8 or not math.isfinite(frequency_penalty) or frequency_penalty<0:
        raise ValueError("invalid quantization configuration")
    if backend not in ("auto","csr","coo"):
        raise ValueError("unknown sparse backend")
    ni,no=dims["in_blocks"],dims["out_blocks"]
    k=rank_in*rank_out
    shape=(no,ni,k)
    nrows,ncols=no*block,ni*block
    index_dtype=torch.uint8 if ibytes==1 else torch.int16

    class SparseSpectralLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features=in_features
            self.out_features=out_features
            self.block=block
            self.rank_in=rank_in
            self.rank_out=rank_out
            self.backend=backend
            self.used_backend=None
            self.backend_reason=None
            self.qmax=(1<<(bits-1))-1
            self.frozen=frozen
            basis=torch.tensor(dct_rows(block,block),dtype=torch.float32)
            self.register_buffer("basis",basis,persistent=False)
            # Every tile has exactly K distinct coefficient positions.
            positions=torch.arange(k,dtype=torch.long).to(index_dtype).expand(shape).clone()
            self.register_buffer("positions",positions)
            self.register_buffer("order",None,persistent=False)
            self.register_buffer("coordinates",None,persistent=False)
            self.register_buffer("frequency_table",None,persistent=False)
            self.register_buffer("matrix",None,persistent=False)
            if frozen:
                self.register_buffer("codes",torch.zeros(shape,dtype=torch.int8))
                self.register_buffer("scales",torch.ones((no,ni,1)))
            else:
                self.coefficients=nn.Parameter(torch.zeros(shape))
            if bias:
                self.bias=nn.Parameter(torch.zeros(out_features))
            else:
                self.register_parameter("bias",None)

        @torch.no_grad()
        def initialize(self,weight):
            if self.frozen or tuple(weight.shape)!=(out_features,in_features):
                raise ValueError("invalid dense initialization")
            tiles=F.pad(weight.float(),(0,dims["in_pad"],0,dims["out_pad"])).reshape(
                no,block,ni,block).permute(0,2,1,3)
            full=torch.einsum("ab,ghbc,dc->ghad",self.basis,tiles,self.basis).flatten(-2)
            # Stable, descending magnitude; ties prefer lower flat DCT index.
            indices=full.abs().argsort(dim=-1,descending=True,stable=True)[...,:k].sort(dim=-1).values
            selected=full.gather(-1,indices)
            self.positions.copy_(indices.to(index_dtype))
            self.coefficients.copy_(selected)
            self.order=self.coordinates=self.frequency_table=None
            energy=float(full.square().sum())
            retained=float(selected.square().sum())
            codes,scale=self.quantize(selected)
            quant_error=float((selected-self.dequantize(codes,scale)).square().sum())
            self.initial_projection_diagnostics=dict(
                retained_energy_fraction=retained/energy if energy else 1.,
                unrestricted_dct_topk_energy_fraction=retained/energy if energy else 1.,
                padded_relative_frobenius_error=math.sqrt(max(0.,energy-retained+quant_error)/energy) if energy else 0.)

        def frequencies(self):
            if self.frequency_table is None:
                pos=self.positions.long()
                self.frequency_table=1.+frequency_penalty*((pos//block)+(pos%block)).float()/max(1,2*(block-1))
            return self.frequency_table

        def quantize(self,coefficients):
            normalized=coefficients/self.frequencies()
            scales=(normalized.detach().abs().amax(dim=-1,keepdim=True)/self.qmax).clamp_min(1e-8)
            codes=(normalized/scales).round().clamp(-self.qmax,self.qmax).to(torch.int8)
            return codes,scales

        def dequantize(self,codes,scales):
            return codes.to(scales.dtype)*scales*self.frequencies()

        def geometry(self):
            if self.order is None or self.coordinates is None:
                pos=self.positions.long()
                rows=(torch.arange(no,device=pos.device)[:,None,None]*block+pos//block).flatten()
                cols=(torch.arange(ni,device=pos.device)[None,:,None]*block+pos%block).flatten()
                order=(rows*ncols+cols).argsort()
                self.order=order
                self.coordinates=torch.stack((rows[order],cols[order]))
            return self.order,self.coordinates

        def coo(self,values,drop_zeros=False):
            order,coordinates=self.geometry()
            vals=values.flatten()[order]
            if drop_zeros:
                keep=vals!=0
                vals=vals[keep]
                coordinates=coordinates[:,keep]
            # Row-major sorted unique positions by construction.
            return torch.sparse_coo_tensor(coordinates,vals,(nrows,ncols),
                                           device=vals.device,is_coalesced=True)

        def release_geometry(self):
            self.order=self.coordinates=self.frequency_table=None

        @torch.no_grad()
        def refresh(self):
            if not self.frozen:
                raise RuntimeError("refresh requires frozen coefficients")
            self.release_geometry()
            coo=self.coo(self.dequantize(self.codes,self.scales),drop_zeros=True)
            self.backend_reason=None
            if self.backend=="coo":
                self.matrix=coo
                self.used_backend="coo"
            else:
                try:
                    csr=coo.to_sparse_csr()
                    # int32 row pointers and columns save index storage;
                    # dimensions in this draft model are far below INT32_MAX.
                    self.matrix=torch.sparse_csr_tensor(
                        csr.crow_indices().to(torch.int32),csr.col_indices().to(torch.int32),
                        csr.values(),size=(nrows,ncols),device=csr.device)
                    self.used_backend="csr"
                except (RuntimeError,NotImplementedError) as exc:
                    if self.backend!="auto" or "out of memory" in str(exc).lower():
                        raise
                    self.matrix=coo
                    self.used_backend="coo"
                    self.backend_reason=f"CSR construction unavailable: {str(exc)[:240]}"
            self.release_geometry()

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

        def multiply(self,z):
            if self.frozen:
                if self.matrix is None:
                    self.refresh()
                try:
                    return torch.sparse.mm(self.matrix,z)
                except (RuntimeError,NotImplementedError) as exc:
                    if self.backend!="auto" or self.used_backend!="csr" or "out of memory" in str(exc).lower():
                        raise
                    # Do not silently use a dense kernel. Persist the actual
                    # fallback for subsequent measurements and diagnostics.
                    self.matrix=self.coo(self.dequantize(self.codes,self.scales),drop_zeros=True)
                    self.used_backend="coo"
                    self.backend_reason=f"CSR multiplication unavailable: {str(exc)[:240]}"
                    self.release_geometry()
                    return torch.sparse.mm(self.matrix,z)
            codes,scales=self.quantize(self.coefficients)
            values=self.dequantize(codes,scales)+(self.coefficients-self.coefficients.detach())
            # COO has sparse-value autograd support; CSR is inference-only.
            return torch.sparse.mm(self.coo(values),z)

        def forward(self,x):
            if x.shape[-1]!=in_features:
                raise ValueError("sparse spectral input width mismatch")
            prefix=x.shape[:-1]
            if dims["in_pad"]:
                x=F.pad(x,(0,dims["in_pad"]))
            z=F.linear(x.reshape(-1,ni,block),self.basis).reshape(-1,ncols)
            # Sparse spectral matrix (across all tiles), not reconstructed W.
            y=self.multiply(z.T.contiguous()).T.reshape(-1,no,block)
            y=F.linear(y,self.basis.T).reshape(*prefix,nrows)[...,:out_features]
            return y if self.bias is None else y+self.bias

        def report(self):
            if not self.frozen or self.matrix is None:
                raise RuntimeError("report requires frozen, refreshed sparse layer")
            payload=sum(t.numel()*t.element_size() for t in (self.positions,self.codes,self.scales))
            if self.used_backend=="csr":
                parts=(self.matrix.crow_indices(),self.matrix.col_indices(),self.matrix.values())
            else:
                parts=(self.matrix.indices(),self.matrix.values())
            sparse_bytes=sum(t.numel()*t.element_size() for t in parts)
            basis_bytes=self.basis.numel()*self.basis.element_size()
            result=dict(**dims,rank_in=rank_in,rank_out=rank_out,block=block,bits=bits,topk_per_tile=k,
                dense_weight_bytes=4*dims["dense_elements"],encoded_weight_bytes=payload,
                encoded_weight_ratio=payload/(4*dims["dense_elements"]),
                packed_compute_bytes=sparse_bytes,runtime_weight_bytes=payload+sparse_bytes+basis_bytes,
                basis_bytes=basis_bytes,basis_checkpoint_bytes=0,
                encoded_index_bytes=self.positions.numel()*self.positions.element_size(),
                runtime_nnz=self.matrix._nnz(),sparse_backend=self.used_backend,
                sparse_backend_reason=self.backend_reason,bias_elements=out_features if self.bias is not None else 0)
            if hasattr(self,"initial_projection_diagnostics"):
                result["initial_projection_diagnostics"]=self.initial_projection_diagnostics
            return result

    return SparseSpectralLinear()


def spectralize_sparse(net,config,backend="auto",frozen=False,initialize=True):
    import torch
    for name in ("context","vocabulary"):
        old=net.context[1] if name=="context" else net.out
        ro=config.rank if name=="context" else config.head_output_rank or config.block
        layer=make_sparse_linear(old.in_features,old.out_features,config.block,config.rank,ro,
            config.bits,config.frequency_penalty,bias=old.bias is not None,
            frozen=frozen and not initialize,backend=backend).to(old.weight.device)
        if initialize:
            with torch.no_grad():
                layer.initialize(old.weight.detach())
                if old.bias is not None:
                    layer.bias.copy_(old.bias)
            if frozen:
                layer.freeze()
        if name=="context":
            net.context[1]=layer
        else:
            net.out=layer
    return net
