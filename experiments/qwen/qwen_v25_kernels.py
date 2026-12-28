"""Experimental native Triton kernels. CUDA only; guarded by runtime preflight.

The recurrent kernel preserves FP32 state and processes cached short blocks
without the chunk algorithm's triangular solve. No cache rollback is attempted.
The spectral kernel consumes packed positions, int8 codes and per-tile scales
directly, without materializing dense weights or expanded CSR at inference.
"""
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=tl=None

if triton is not None:
    @triton.jit
    def recurrent_kernel(Q,K,V,G,B,S,Y,O,T:tl.constexpr,H:tl.constexpr,
                         DK:tl.constexpr,DV:tl.constexpr,BK:tl.constexpr,
                         BV:tl.constexpr,NORM:tl.constexpr):
        bh=tl.program_id(0)
        batch=bh//H; head=bh%H
        ki=tl.arange(0,BK)
        vi=tl.program_id(1)*BV+tl.arange(0,BV)
        off=bh*DK*DV+ki[:,None]*DV+vi[None,:]
        mask=(ki[:,None]<DK)&(vi[None,:]<DV)
        state=tl.load(S+off,mask,0).to(tl.float32)
        for t in range(T):
            prefix=(batch*T+t)*H+head
            q=tl.load(Q+prefix*DK+ki,ki<DK,0).to(tl.float32)
            k=tl.load(K+prefix*DK+ki,ki<DK,0).to(tl.float32)
            if NORM:
                q=(q*tl.rsqrt(tl.sum(q*q,0)+1.e-6)).to(Q.dtype.element_ty).to(tl.float32)
                k=(k*tl.rsqrt(tl.sum(k*k,0)+1.e-6)).to(K.dtype.element_ty).to(tl.float32)
            q=q*(DK**-0.5)
            v=tl.load(V+prefix*DV+vi,vi<DV,0).to(tl.float32)
            g=tl.exp(tl.load(G+prefix).to(tl.float32))
            beta=tl.load(B+prefix).to(tl.float32)
            state=state*g
            mem=tl.sum(state*k[:,None],0)
            state=state+k[:,None]*((v-mem)*beta)[None,:]
            result=tl.sum(state*q[:,None],0)
            tl.store(Y+prefix*DV+vi,result,vi<DV)
        tl.store(O+off,state,mask)

    @triton.jit
    def packed_kernel(X,P,C,S,Y,NI:tl.constexpr,NO:tl.constexpr,
                      B:tl.constexpr,K:tl.constexpr,R:tl.constexpr,
                      BR:tl.constexpr,PENALTY:tl.constexpr):
        sample=tl.program_id(0); tile=tl.program_id(1)
        i=tl.arange(0,R)
        offset=tile*NI*K+i
        mask=i<NI*K
        pos=tl.load(P+offset,mask,0).to(tl.int32)
        row=pos//B;freq=pos%B
        code=tl.load(C+offset,mask,0).to(tl.float32)
        scale=tl.load(S+tile*NI+i//K,mask,0)
        x=tl.load(X+sample*NI*B+(i//K)*B+freq,mask,0)
        value=code*scale*(1.+PENALTY*(row+freq)/(2*(B-1)))*x
        rows=tl.arange(0,BR)
        contrib=tl.where((rows[:,None]==row[None,:])&mask[None,:],value[None,:],0.)
        tl.store(Y+sample*NO*B+tile*B+rows,tl.sum(contrib,1),rows<B)


def recurrent_supported(query,key,value,g,beta,initial_state,**kwargs):
    if (triton is None or any(x is None for x in (query,key,value,g,beta,initial_state))
            or key.ndim!=4):return False
    b,t,h,dk=key.shape
    dv=value.shape[-1]
    return (key.is_cuda and 1<t<=32 and query.shape==key.shape
            and value.shape[:3]==(b,t,h) and g.shape==(b,t,h) and beta.shape==(b,t,h)
            and initial_state.shape==(b,h,dk,dv) and dk<=256 and dv<=256
            and kwargs.get("cu_seqlens") is None)


def recurrent(query,key,value,g,beta,initial_state,output_final_state,
              use_qk_l2norm_in_kernel=False,**kwargs):
    import torch
    if not recurrent_supported(query,key,value,g,beta,initial_state,**kwargs):
        raise ValueError("unsupported recurrent geometry or missing Triton")
    b,t,h,dk=key.shape
    dv=value.shape[-1]
    q,k,v,g,beta,s=[x.contiguous() for x in (query,key,value,g,beta,initial_state)]
    y=torch.empty_like(v,dtype=query.dtype)
    final=torch.empty_like(s,dtype=torch.float32)
    recurrent_kernel[(b*h,triton.cdiv(dv,16))](q,k,v,g,beta,s,y,final,t,h,dk,dv,
        triton.next_power_of_2(dk),16,use_qk_l2norm_in_kernel,num_warps=4)
    return y,final if output_final_state else None


def packed_layer(layer):
    """Reuse the frozen layer's compact buffers; discard the expanded matrix."""
    import torch
    from torch import nn
    import torch.nn.functional as F
    if triton is None:raise RuntimeError("Triton unavailable")
    if not layer.frozen:raise ValueError("pack after freezing")
    class Packed(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features=layer.in_features;self.out_features=layer.out_features
            self.block=layer.block;self.rank_in=layer.rank_in;self.rank_out=layer.rank_out
            for key in ("positions","codes","scales","basis"):
                self.register_buffer(key,getattr(layer,key),persistent=key!="basis")
            self.bias=layer.bias
            self.frozen=True
        def forward(self,x):
            if not x.is_cuda:raise RuntimeError("packed kernel requires CUDA")
            prefix=x.shape[:-1];b=self.block
            no,ni,k=self.codes.shape
            z=F.linear(F.pad(x,(0,ni*b-self.in_features)).reshape(-1,ni,b),self.basis)
            z=z.contiguous()
            y=torch.empty((z.shape[0],no*b),device=z.device,dtype=torch.float32)
            packed_kernel[(z.shape[0],no)](z,self.positions,self.codes,self.scales,y,
                ni,no,b,k,triton.next_power_of_2(ni*k),triton.next_power_of_2(b),1.,num_warps=4)
            y=F.linear(y.reshape(-1,no,b),self.basis.T).reshape(*prefix,no*b)[...,:self.out_features]
            return y if self.bias is None else y+self.bias
        def report(self):
            payload=sum(t.numel()*t.element_size() for t in (self.positions,self.codes,self.scales))
            basis=self.basis.numel()*self.basis.element_size()
            return dict(encoded_weight_bytes=payload,packed_compute_bytes=payload,
                        runtime_weight_bytes=payload+basis,
                        dense_weight_bytes=4*self.in_features*self.out_features,
                        sparse_backend="triton-packed-int8-fp32")
    return Packed()


def packed_net(net,probe,device):
    """Numerical and proposal preflight. Returns distinct model, or None.
    Do not silently relabel CSR as packed on failure."""
    import torch
    import copy
    try:
        # Construct only after saving original reference output.
        h,a=probe["h"].to(device),probe["a"].to(device)
        with torch.inference_mode():
            ref=net.propose_batch(h,a)[0]
            tests=[]
            for layer in (net.context[1],net.out):
                x=torch.randn(4,layer.in_features,device=device)
                y=layer(x)
                candidate=packed_layer(layer)
                z=candidate(x)
                tests.append(bool(torch.allclose(y,z,atol=2e-4,rtol=2e-4)))
            if not all(tests):return None,"packed linear numerical mismatch"
            # Deepcopy sparse CSR is not supported on some versions. Temporarily
            # clear its nonpersistent cache; restore it even if deepcopy fails.
            layers=(net.context[1],net.out)
            old=[x.matrix for x in layers]
            try:
                for x in layers:x.matrix=None
                new=copy.deepcopy(net)
            finally:
                for x,m in zip(layers,old):x.matrix=m
            new.context[1]=packed_layer(new.context[1]);new.out=packed_layer(new.out)
            pred=new.propose_batch(h,a)[0]
            torch.cuda.synchronize(device)
            if not torch.equal(ref,pred):return None,"packed proposal mismatch"
            return new.eval(),"passed"
    except Exception as exc:
        if "out of memory" in str(exc).lower():raise
        return None,f"{type(exc).__name__}: {str(exc)[:240]}"
