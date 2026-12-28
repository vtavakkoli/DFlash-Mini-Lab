"""Low-launch causal inference with fused GRU update and fixed-horizon CUDA graphs."""
import statistics
import time
from experiments.qwen.qwen_v26_causal import auxiliary
from experiments.qwen.qwen_v25_kernels import triton,tl

if triton is not None:
    @triton.jit
    def gru_step(TABLE,PREV,POS,HR,H,OUT,D:tl.constexpr,R:tl.constexpr):
        i=tl.arange(0,R);token=tl.load(PREV).to(tl.int32)
        ir=tl.load(TABLE+token*3*D+i,i<D,0)+tl.load(POS+i,i<D,0)
        iz=tl.load(TABLE+token*3*D+D+i,i<D,0)+tl.load(POS+D+i,i<D,0)
        inn=tl.load(TABLE+token*3*D+2*D+i,i<D,0)+tl.load(POS+2*D+i,i<D,0)
        hr=tl.load(HR+i,i<D,0);hz=tl.load(HR+D+i,i<D,0);hn=tl.load(HR+2*D+i,i<D,0)
        old=tl.load(H+i,i<D,0)
        r=1./(1.+tl.exp(-(ir+hr)));z=1./(1.+tl.exp(-(iz+hz)))
        x=inn+r*hn
        # Stable tanh for the GRU candidate.
        n=2./(1.+tl.exp(-2.*x))-1.
        tl.store(OUT+i,(1.-z)*n+z*old,i<D)


class Fused:
    """Fold embedding->anchor->input gates and optional teacher head.
    Hidden-to-hidden remains a GEMM; the pointwise GRU update is one Triton
    kernel. No model parameters are changed. Extra table bytes are reported.
    """
    def __init__(self,net):
        import torch
        import torch.nn.functional as F
        if triton is None:raise RuntimeError("Triton unavailable")
        self.net=net
        with torch.inference_mode():
            self.table=F.linear(net.anchor(net.emb.weight),net.cell.weight_ih,net.cell.bias_ih).contiguous()
            self.pos=F.linear(net.positions,net.cell.weight_ih,None).contiguous()
            self.weight=self.bias=None
            if net.shared:
                weight=net.teacher_weight@net.hidden_head.weight
                self.weight=torch.cat((weight,net.oov_head.weight),0).contiguous()
                b=net.teacher_bias
                if b is None:b=torch.zeros(net.vocab_size,device=weight.device,dtype=weight.dtype)
                self.bias=torch.cat((b,net.oov_head.bias),0).contiguous()
        self.extra_bytes=sum(t.numel()*t.element_size() for t in (self.table,self.pos,self.weight,self.bias) if t is not None)
    def __call__(self,h,a,k):
        import torch
        import torch.nn.functional as F
        net=self.net
        if h.shape[0]!=1:raise ValueError("fused rollout only supports batch 1")
        state=net.context(h.float()).contiguous();previous=a.contiguous()
        predictions=[];features=[];aux=[]
        d=state.shape[-1]
        for j in range(k):
            hr=F.linear(state,net.cell.weight_hh,net.cell.bias_hh).contiguous()
            new=torch.empty_like(state)
            gru_step[(1,)](self.table,previous,self.pos[j],hr,state,new,d,triton.next_power_of_2(d),num_warps=4)
            state=new;x=state
            for block in net.blocks:x=x+block(x)
            scores=F.linear(x,self.weight,self.bias) if self.weight is not None else net.scores(x)
            previous=scores.argmax(-1)
            predictions.append(previous);features.append(x);aux.append(auxiliary(scores))
        ids=torch.stack(predictions,1);f=torch.stack(features,1);u=torch.stack(aux,1)
        return ids,net.survival(f,u)


class Graph:
    """Single fixed horizon graph. Copies new inputs into capture buffers;
    all output tensors belong to the graph and must be consumed immediately."""
    def __init__(self,fn,h,a,k):
        import torch
        self.h=h.clone().contiguous();self.a=a.clone().contiguous()
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream(device=h.device)
        stream.wait_stream(torch.cuda.current_stream(h.device))
        with torch.cuda.stream(stream),torch.inference_mode():
            for _ in range(3):fn(self.h,self.a,k)
        torch.cuda.current_stream(h.device).wait_stream(stream)
        torch.cuda.synchronize(h.device)
        with torch.inference_mode(),torch.cuda.graph(self.graph,stream=stream):
            self.output=fn(self.h,self.a,k)
        torch.cuda.synchronize(h.device)
    def __call__(self,h,a,k):
        self.h.copy_(h);self.a.copy_(a)
        self.graph.replay()
        return self.output


def eager(net,h,a,k):
    ids,f,u=net.propose_batch(h,a,horizon=k)
    return ids,net.survival(f,u)


class Runtime:
    """Measure all candidate paths on calibration inputs, per horizon, once.
    Admit fusion/graph only if candidate IDs and confidence agree and p90
    latency wins >=2%. On unsupported hardware the eager path remains usable.
    """
    def __init__(self,net,probe,device,widths,enable=True,allow_graph=True,repeats=12):
        import torch
        self.net=net;self.paths={};self.details={};self.calls={}
        initial_allocated=torch.cuda.memory_allocated(device)
        self.fused=None;self.fusion_reason="disabled";self.extra_bytes=0
        self.eager=lambda h,a,k:eager(net,h,a,k)
        if enable:
            try:
                self.fused=Fused(net);self.fusion_reason="available";self.extra_bytes=self.fused.extra_bytes
            except Exception as exc:
                if "out of memory" in str(exc).lower():raise
                self.fusion_reason=f"{type(exc).__name__}: {str(exc)[:200]}"
        h=probe["h"].float().to(device);a=probe["a"].to(device)
        count=min(len(h),8)
        horizons=sorted({min(net.horizon,w-1) for w in widths if w>=2}|{1,net.horizon})
        def validate(fn,k):
            for i in range(count):
                x,y=h[i:i+1],a[i:i+1];p,s=self.eager(x,y,k);q,t=fn(x,y,k)
                if not torch.equal(p,q) or not torch.allclose(s,t,rtol=2e-3,atol=2e-4):
                    return False
            return True
        def latency(fn,k):
            for i in range(3):
                x,y=h[i%count:i%count+1],a[i%count:i%count+1];fn(x,y,k)
            times=[]
            for i in range(repeats):
                x,y=h[i%count:i%count+1],a[i%count:i%count+1]
                torch.cuda.synchronize(device);t=time.perf_counter()
                p,s=fn(x,y,k);p.tolist();s.tolist();torch.cuda.synchronize(device)
                times.append(time.perf_counter()-t)
            return dict(median_ms=1e3*statistics.median(times),p90_ms=1e3*sorted(times)[int(.9*(len(times)-1))],samples=len(times))
        with torch.inference_mode():
            for k in horizons:
                ref=latency(self.eager,k);best=self.eager;name="eager";cost=ref
                reports={"eager":dict(**ref,exact=True)}
                variants=[]
                if self.fused is not None:variants.append(("fused",self.fused))
                # Try a graph of the eager path as well as a graph of the
                # fused path; neither is silently relabelled on failure.
                # Do not capture the experimental CSR/COO sparse.mm path:
                # CUDA sparse-library capture support depends on the installed stack.
                # Native packed Triton and dense layers remain graph candidates.
                sparse_mm=any(getattr(m,"matrix",None) is not None
                    and getattr(m.matrix,"layout",torch.strided)!=torch.strided for m in net.modules())
                if enable and allow_graph and sparse_mm:
                    reports["graph_eager"]=dict(exact=False,error="CSR/COO graph capture disabled")
                    reports["graph_fused"]=dict(exact=False,error="CSR/COO graph capture disabled")
                if enable and allow_graph and not sparse_mm:
                    for label,fn in [("graph_eager",self.eager)]+([("graph_fused",self.fused)] if self.fused else []):
                        try:variants.append((label,Graph(fn,h[:1],a[:1],k)))
                        except Exception as exc:
                            if "out of memory" in str(exc).lower():raise
                            reports[label]=dict(exact=False,error=f"{type(exc).__name__}: {str(exc)[:200]}")
                for label,fn in variants:
                    try:
                        if not validate(fn,k):
                            reports[label]=dict(exact=False,error="proposal/confidence mismatch");continue
                        c=latency(fn,k);reports[label]=dict(**c,exact=True)
                        if c["p90_ms"]<cost["p90_ms"] and c["p90_ms"]<=ref["p90_ms"]*.98:
                            best,name,cost=fn,label,c
                    except Exception as exc:
                        if "out of memory" in str(exc).lower():raise
                        reports[label]=dict(exact=False,error=f"{type(exc).__name__}: {str(exc)[:200]}")
                self.paths[k]=(best,name,cost["p90_ms"]/1000)
                self.details[str(k)]=dict(selected=name,selected_p90_ms=cost["p90_ms"],candidates=reports)
                print(f"V26 proposal horizon={k} backend={name} p90={cost['p90_ms']:.3f}ms",flush=True)
        self.horizons=sorted(self.paths)
        self.allocated_delta_bytes=max(0,torch.cuda.memory_allocated(device)-initial_allocated)
    def available(self,cap):return [k for k in self.horizons if k<=cap]
    def cost(self,k):return self.paths[k][2]
    def propose(self,h,a,k,force_eager=False):
        fn,label,_=self.paths[k]
        if force_eager:fn,label=self.eager,"eager"
        p,s=fn(h.float(),a,k)
        self.calls[label]=self.calls.get(label,0)+1
        return p[0].tolist(),s[0].tolist()
    def report(self):
        return dict(horizons=self.details,fusion_reason=self.fusion_reason,fused_extra_bytes=self.extra_bytes,allocated_delta_bytes=self.allocated_delta_bytes,
                    note="Fixed-horizon batch-1 graph includes drafter only; target verification is not graph-captured.")
