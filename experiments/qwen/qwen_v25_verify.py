"""Measure original vs short recurrent CUDA verification on each worker GPU."""
import contextlib
import inspect
import statistics
import time
from experiments.qwen.qwen_v24_decode import TargetForward
from experiments.qwen.qwen_v25_kernels import recurrent,recurrent_supported,triton


class Dispatch:
    """Scoped, version-checked routing. Qwen's convolution, attention, cache
    ownership, and replay semantics are unchanged. Never patch global state
    outside a single-process benchmark context.
    """
    def __init__(self,model,backend):
        self.backend=backend
        self.sites=[];self.hits=0;self.widths=set()
        seen=set()
        for module in model.modules():
            if "GatedDeltaNet" not in type(module).__name__:continue
            if callable(getattr(module,"chunk_gated_delta_rule",None)) and callable(getattr(module,"recurrent_gated_delta_rule",None)):
                obj=module;chunk="chunk_gated_delta_rule";rec="recurrent_gated_delta_rule"
            else:
                obj=inspect.getmodule(type(module))
                chunk="torch_chunk_gated_delta_rule";rec="torch_recurrent_gated_delta_rule"
            if obj is None or id(obj) in seen:continue
            original=getattr(obj,chunk,None);native=getattr(obj,rec,None)
            if not callable(original) or not callable(native):continue
            seen.add(id(obj));self.sites.append((obj,chunk,original,native))

    @contextlib.contextmanager
    def enabled(self,widths=None):
        allowed=self.widths if widths is None else set(widths)
        changed=[]
        def wrap(original,native):
            def call(query,key,value,*args,**kwargs):
                # Match supported HF calling convention; unknown positional
                # variants, packed sequences and prefill use the original path.
                if (args or key.ndim!=4 or key.shape[1] not in allowed
                    or kwargs.get("initial_state") is None or kwargs.get("cu_seqlens") is not None
                    or not kwargs.get("output_final_state",False)):
                    return original(query,key,value,*args,**kwargs)
                if self.backend=="triton" and not recurrent_supported(query,key,value,
                        kwargs.get("g"),kwargs.get("beta"),kwargs.get("initial_state"),**{
                            "cu_seqlens":kwargs.get("cu_seqlens")}):
                    return original(query,key,value,*args,**kwargs)
                self.hits+=1
                opts=dict(kwargs);opts.pop("chunk_size",None)
                if self.backend=="native":
                    return native(query,key,value,**opts)
                return recurrent(query,key,value,**opts)
            return call
        try:
            for obj,name,orig,native in self.sites:
                setattr(obj,name,wrap(orig,native));changed.append((obj,name,orig))
            yield
        finally:
            for obj,name,orig in reversed(changed):setattr(obj,name,orig)


def cuda_profile(model,tok,device,snapshotter,a):
    import torch
    sync=lambda:torch.cuda.synchronize(device)
    forward=TargetForward(model,device,True,a.last_logits)
    backends=[] if a.verify_backend=="original" else (
        ["triton","native"] if a.verify_backend=="auto" else [a.verify_backend])
    dispatches={b:Dispatch(model,b) for b in backends if b!="triton" or triton is not None}
    rows=[];widths=sorted({1,*[w for w in a.profile_widths if 2<=w<=a.width]})
    if not widths:raise ValueError("empty CUDA profile")
    seeds=["Cached execution measures the numerical behavior of a recurrent state. ",
           "A technician checks a circuit, compares readings and records observations. "]
    def measured(cache,block,verify):
        trial,_=snapshotter.clone(cache)
        sync();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        t=time.perf_counter();stream=torch.cuda.current_stream(device);start.record(stream)
        result=forward(block,trial,verify)
        end.record(stream);sync()
        return result,start.elapsed_time(end),(time.perf_counter()-t)*1000
    with torch.inference_mode():
        for context in sorted(set(a.profile_contexts)):
            for seed in seeds:
                ids=tok(seed,add_special_tokens=False).input_ids
                prompt=(ids*((context+len(ids)-1)//len(ids)))[:context]
                base,pred,_=forward(prompt,None,False)
                cache,_=snapshotter.clone(base);truth=[pred[-1]]
                for _ in range(max(widths)+4):
                    cache,p,_=forward([truth[-1]],cache,False);truth.append(p[-1])
                for width in widths:
                    block=truth[:width]
                    names=["original"]+[b for b,d in dispatches.items() if d.sites and 1<width<=32]
                    for name in names:
                        dispatch=dispatches.get(name)
                        hits=0;error=None;exact=True;gpu=[];wall=[]
                        try:
                            ctx=dispatch.enabled([width]) if dispatch else contextlib.nullcontext()
                            with ctx:
                                before=dispatch.hits if dispatch else 0
                                # Warmup compiles the kernel outside timing.
                                measured(base,block,width>1)
                                for _ in range(a.profile_repeats):
                                    (trial,p,_),g,w=measured(base,block,width>1)
                                    gpu.append(g);wall.append(w)
                                    exact=exact and p==truth[1:width+1]
                                    for j in range(3):
                                        trial,q,_=forward([p[-1]],trial,False);p=q
                                        exact=exact and p[-1]==truth[width+j+1]
                                # Also test non-greedy trial tokens, because real
                                # verification must detect wrong proposals.
                                if width>1:
                                    wrong=list(block);wrong[1]=1 if wrong[1]==0 else 0
                                    _,wrong_pred,_=forward(wrong,snapshotter.clone(base)[0],True)
                                    exact=exact and wrong_pred[0]==truth[1]
                                hits=dispatch.hits-before if dispatch else 0
                        except Exception as exc:
                            if "out of memory" in str(exc).lower():raise
                            if name=="original":raise
                            error=f"{type(exc).__name__}: {str(exc)[:240]}";exact=False
                        if dispatch and hits==0:exact=False
                        rows.append(dict(context=context,seed=seed,width=width,backend=name,exact=exact,
                            kernel_calls=hits,error=error,cuda_ms=statistics.median(gpu) if gpu else None,
                            wall_ms=statistics.median(wall) if wall else None,samples=len(gpu)))
                    print(f"CUDA profile context={context} width={width} "
                          +" ".join(f"{r['backend']}={r['wall_ms']}ms exact={r['exact']}" for r in rows[-len(names):]),flush=True)
    # Choose one backend, not a mix. Widths must pass all contexts and both
    # seeds, and show a >=5% wall gain at EVERY paired calibration point.
    eligible={}
    for name in dispatches:
        accepted=[]
        for width in widths[1:]:
            base=[r for r in rows if r["width"]==width and r["backend"]=="original"]
            trial=[r for r in rows if r["width"]==width and r["backend"]==name]
            if len(base)==len(trial) and trial and all(t["exact"] and b["exact"]
                and t["wall_ms"] is not None and b["wall_ms"]>=1.05*t["wall_ms"]
                for b,t in zip(base,trial)):accepted.append(width)
        eligible[name]=accepted
    selected=max(eligible,key=lambda k:len(eligible[k]),default="original")
    active=dispatches.get(selected)
    if active and eligible[selected]:active.widths=set(eligible[selected])
    else:active=None;selected="original"
    report=dict(rows=rows,eligible_widths=eligible,selected_backend=selected,
        selected_widths=sorted(active.widths) if active else [],triton_available=triton is not None,
        hook_sites={k:len(v.sites) for k,v in dispatches.items()},
        note="CUDA event intervals include launch gaps; wall times include target forward, not cloning. No replay-free claim.")
    # Optional actual kernel trace, separate from measurements.
    if a.trace_cuda:
        from pathlib import Path
        path=Path(a.output).with_suffix(".cuda-trace.json");path.parent.mkdir(parents=True,exist_ok=True)
        with torch.inference_mode(),torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            measured(base,truth[:1],False)
            for w in widths[1:]:measured(base,truth[:w],True)
            if active:
                with active.enabled():
                    for w in sorted(active.widths):measured(base,truth[:w],True)
        prof.export_chrome_trace(str(path))
        report["chrome_trace"]=str(path)
        try:
            report["kernel_summary"]=prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=30)
        except (AttributeError,RuntimeError,ValueError):
            report["kernel_summary"]=prof.key_averages().table(sort_by="self_device_time_total",row_limit=30)
    return report,active


def route(dispatch):
    return dispatch.enabled() if dispatch else contextlib.nullcontext()
