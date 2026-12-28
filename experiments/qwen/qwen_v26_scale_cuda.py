"""Experimental native one-token GatedDeltaNet kernel, gated by exact GPU preflight.

The kernel is the validated V25 recurrent recurrence specialized to T=1. It
does not capture dynamic caches, patch attention, or change target weights.
"""
import contextlib
import inspect
import statistics
import time
from experiments.qwen.qwen_v25_kernels import triton
from experiments.qwen.qwen_v24_decode import TargetForward


def supported(q,k,v,g,beta,s,kw):
    if triton is None or any(x is None for x in (q,k,v,g,beta,s)) or k.ndim!=4:
        return False
    b,t,h,dk=k.shape
    if v.ndim!=4:return False
    dv=v.shape[-1]
    return (t==1 and k.is_cuda and q.shape==k.shape and v.shape[:3]==(b,t,h)
            and g.shape==(b,t,h) and beta.shape==(b,t,h) and s.shape==(b,h,dk,dv)
            and dk<=256 and dv<=256 and kw.get("cu_seqlens") is None
            and kw.get("output_final_state",False)
            and set(kw)<= {"g","beta","initial_state","output_final_state","use_qk_l2norm_in_kernel","cu_seqlens","use_cache","output_hidden_states","output_attentions","return_dict"})


def one_token(q,k,v,**kw):
    import torch
    from experiments.qwen.qwen_v25_kernels import recurrent_kernel
    g,beta,s=(kw[x] for x in ("g","beta","initial_state"))
    b,t,h,dk=k.shape;dv=v.shape[-1]
    q,k,v,g,beta,s=[x.contiguous() for x in (q,k,v,g,beta,s)]
    y=torch.empty_like(v,dtype=q.dtype);final=torch.empty_like(s,dtype=torch.float32)
    recurrent_kernel[(b*h,triton.cdiv(dv,16))](q,k,v,g,beta,s,y,final,1,h,dk,dv,
        triton.next_power_of_2(dk),16,kw.get("use_qk_l2norm_in_kernel",False),num_warps=4)
    return y,final


class GreedyDispatch:
    def __init__(self,model):
        self.sites=[];self.hits=0;seen=set()
        for m in model.modules():
            if "GatedDeltaNet" not in type(m).__name__:continue
            if callable(getattr(m,"recurrent_gated_delta_rule",None)):
                obj,name=m,"recurrent_gated_delta_rule"
            else:
                obj,name=inspect.getmodule(type(m)),"torch_recurrent_gated_delta_rule"
            if obj is None or (id(obj),name) in seen or not callable(getattr(obj,name,None)):continue
            seen.add((id(obj),name));self.sites.append((obj,name))

    @contextlib.contextmanager
    def enabled(self):
        changed=[]
        def wrap(original):
            def call(q,k,v,*args,**kw):
                if args or not supported(q,k,v,kw.get("g"),kw.get("beta"),kw.get("initial_state"),kw):
                    return original(q,k,v,*args,**kw)
                self.hits+=1
                return one_token(q,k,v,**kw)
            return call
        try:
            for obj,name in self.sites:
                old=getattr(obj,name);setattr(obj,name,wrap(old));changed.append((obj,name,old))
            yield
        finally:
            for obj,name,old in reversed(changed):setattr(obj,name,old)


def greedy(forward,prompt,n,eos,sync=lambda:None):
    """Ordinary cached argmax. Timing includes prefill, EOS and host dispatch."""
    sync();start=time.perf_counter();cache,p,_=forward(prompt,None,False)
    calls=1;out=[];nxt=p[-1]
    while len(out)<n:
        out.append(nxt)
        if nxt in eos or len(out)==n:break
        cache,p,_=forward([nxt],cache,False);calls+=1;nxt=p[-1]
    sync()
    return out,dict(seconds=time.perf_counter()-start,tokens=len(out),target_calls=calls,
        proposed=0,accepted=0,rounds=0,replay_tokens=0,checkpoint_commits=0)


def calibrate(model,tok,device,contexts,repeats=2,last_logits=False,enabled=False):
    """Compare native greedily decoded IDs to original, then choose on only
    calibration data. The selection is frozen before independent prompts."""
    import torch
    d=GreedyDispatch(model);rows=[]
    if not enabled or triton is None or not d.sites:
        return None,dict(selected="original",reason="disabled or no supported Triton hook",rows=rows)
    sync=lambda:torch.cuda.synchronize(device)
    forward=TargetForward(model,device,False,last_logits)
    raw=TargetForward(model,device,False,False)
    # Separate authored calibration sequences; not held-out evaluation prompts.
    steps=48
    texts=("A calibration device records measurements in a notebook. ",
           "A reader compares two neutral descriptions of a process. ",
           "Explain how a compass and a printed map can be used together. ",
           "A dialogue between a baker and a chemist about yeast begins: ",
           "List the practical steps for organizing a collection of books. ",
           "Describe a simple experiment for comparing the strength of paper. ")
    with torch.inference_mode():
        for length in contexts:
            for text in texts:
                words=tok(text,add_special_tokens=False).input_ids
                prompt=(words*((length+len(words)-1)//len(words)))[:length]
                before=d.hits;ordinary=[];candidate=[];exact=True;error=None
                try:
                    ref,_=greedy(raw,prompt,steps,set(),sync)
                    with d.enabled():trial,_=greedy(forward,prompt,steps,set(),sync)
                    exact=ref==trial
                    for i in range(repeats):
                        order=("original","native") if i%2==0 else ("native","original")
                        for name in order:
                            with (d.enabled() if name=="native" else contextlib.nullcontext()):
                                ids,m=greedy(forward,prompt,steps,set(),sync)
                            exact=exact and ids==ref
                            (candidate if name=="native" else ordinary).append(m["seconds"])
                except Exception as exc:
                    exact=False;error=f"{type(exc).__name__}: {str(exc)[:240]}"
                    if "out of memory" in str(exc).lower():torch.cuda.empty_cache()
                hits=d.hits-before
                rows.append(dict(context=length,calibration_text=text,tokens=steps,exact=exact and hits>0,kernel_calls=hits,
                    original_seconds=statistics.median(ordinary) if ordinary else None,
                    native_seconds=statistics.median(candidate) if candidate else None,error=error))
    admit=bool(rows and all(r["exact"] and r["native_seconds"] is not None
        and r["original_seconds"]>=1.02*r["native_seconds"] for r in rows))
    return d if admit else None,dict(selected="triton_t1" if admit else "original",
        reason="exact and >=2% gain on every calibration point" if admit else "native path unsupported, mismatch or insufficient calibration gain",
        rows=rows,hook_sites=len(d.sites))
