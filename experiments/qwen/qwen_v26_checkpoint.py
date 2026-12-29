"""Transactional prefix checkpoints for supported Qwen3.5 hybrid caches.

Only tested DynamicCache/LinearAttentionLayer/DynamicLayer contracts are
eligible. The speculative trial owns its state. A prefix checkpoint records
recurrent state at every accepted token and convolution history is retained
by the installed cache API; attention KV is cropped only on the trial.
"""
import contextlib
import math
import statistics
import time
from experiments.qwen.qwen_v25_kernels import triton,tl,recurrent_supported
from experiments.qwen.qwen_v25_verify import Dispatch
from experiments.qwen.qwen_v24_verify import CostTable,verify_round,prefix_distribution,monotone_survival,modes,percentile
from experiments.qwen.run_qwen_v20 import append_only_update

if triton is not None:
    @triton.jit
    def checkpoint_kernel(Q,K,V,G,B,S,Y,O,T:tl.constexpr,H:tl.constexpr,
                         DK:tl.constexpr,DV:tl.constexpr,NH:tl.constexpr,BK:tl.constexpr,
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
            tl.store(O+t*NH*DK*DV+off,state,mask)

def checkpoints(query,key,value,g,beta,initial_state,output_final_state,
                use_qk_l2norm_in_kernel=False,**kw):
    import torch
    if not recurrent_supported(query,key,value,g,beta,initial_state,**kw):raise ValueError("unsupported recurrent geometry")
    b,t,h,dk=key.shape;dv=value.shape[-1]
    q,k,v,g,beta,s=[x.contiguous() for x in (query,key,value,g,beta,initial_state)]
    y=torch.empty_like(v,dtype=query.dtype)
    states=torch.empty((t,b,h,dk,dv),device=s.device,dtype=torch.float32)
    checkpoint_kernel[(b*h,triton.cdiv(dv,16))](q,k,v,g,beta,s,y,states,t,h,dk,dv,b*h,
         triton.next_power_of_2(dk),16,use_qk_l2norm_in_kernel,num_warps=4)
    return y,states


def accepted_count(block,predicted):
    if not block or len(block)!=len(predicted):raise ValueError("invalid verification results")
    good=1
    for guess,truth in zip(block[1:],predicted[:-1]):
        if guess!=truth:break
        good+=1
    return good


class PrefixCheckpointer:
    def __init__(self,model,device,snapshotter,budget_mb=256):
        self.model=model;self.device=device;self.snapshotter=snapshotter
        self.sites=Dispatch(model,"triton").sites
        self.budget_bytes=int(budget_mb*1024*1024)
        self.widths=set();self.hits=0;self.target_calls=0
        self.reason="awaiting preflight";self._contract=None
    def geometry(self,cache,width):
        if self._contract is None:
            from transformers import cache_utils
            dynamic=getattr(cache_utils,"DynamicCache",None)
            kv=getattr(cache_utils,"DynamicLayer",None)
            linear=getattr(cache_utils,"LinearAttentionLayer",None)
            self._contract=(dynamic,kv,linear,kv is not None and append_only_update(kv))
        dynamic,kv,linear,append_only=self._contract
        if (triton is None or not self.sites or type(cache) is not dynamic or kv is None or linear is None
            or not callable(getattr(cache,"activate_past_recording",None))
            or not callable(getattr(cache,"crop",None)) or not append_only
            or getattr(cache,"offloading",False) or width<2 or width>32):
            raise ValueError("unsupported dynamic hybrid cache contract")
        recurrent=[];total=0
        for layer in cache.layers:
            if type(layer) is kv:
                if not getattr(layer,"is_initialized",False):raise ValueError("uninitialized attention cache")
                continue
            if type(layer) is not linear:raise ValueError(f"unrecognized cache layer {type(layer).__name__}")
            if (getattr(layer,"record_past",True) or getattr(layer,"number_of_states",0)!=1
                or not layer.has_previous_state.get(0) or not layer.is_recurrent_states_initialized.get(0)
                or not layer.is_conv_states_initialized.get(0)):
                raise ValueError("unexpected recurrent cache state")
            s=layer.recurrent_states[0]
            if s.ndim!=4 or layer.conv_states[0].shape[-1]!=layer.conv_kernel_size[0]:
                raise ValueError("unexpected state geometry")
            total+=width*s.numel()*4;recurrent.append(layer)
        if not recurrent or total>self.budget_bytes:raise ValueError("checkpoint memory budget exceeded or no recurrent layers")
        return recurrent,total
    @contextlib.contextmanager
    def record(self,expected,records,width):
        # Dispatch V25 may already be active; always restore the CURRENT callable.
        changed=[]
        def wrap(current):
            def call(query,key,value,*args,**kw):
                initial=kw.get("initial_state")
                if (args or initial is None or key.ndim!=4 or key.shape[1]!=width
                    or initial.data_ptr() not in expected
                    or not kw.get("output_final_state",False)
                    or not recurrent_supported(query,key,value,kw.get("g"),kw.get("beta"),initial,
                                               cu_seqlens=kw.get("cu_seqlens"))):
                    return current(query,key,value,*args,**kw)
                pointer=initial.data_ptr()
                if pointer in records:raise RuntimeError("duplicate recurrent layer recording")
                options=dict(kw);options.pop("chunk_size",None)
                y,states=checkpoints(query,key,value,**options)
                records[pointer]=states;self.hits+=1
                return y,states[-1]
            return call
        try:
            for obj,name,_,_ in self.sites:
                current=getattr(obj,name);setattr(obj,name,wrap(current));changed.append((obj,name,current))
            yield
        finally:
            for obj,name,current in reversed(changed):setattr(obj,name,current)
    def round(self,cache,block,sync=lambda:None,replay_forward=None):
        """One full trial; restore exact prefix state without target replay.
        Never mutate the committed cache. Runtime contract failure is explicit;
        only the caller may fall back using the untouched original cache."""
        import torch
        if len(block)<2:raise ValueError("checkpoint requires >1 token")
        self.geometry(cache,len(block))
        t=time.perf_counter()
        trial,shared=self.snapshotter.clone(cache)
        layers,total=self.geometry(trial,len(block))
        expected={layer.recurrent_states[0].data_ptr():layer for layer in layers}
        if len(expected)!=len(layers):raise ValueError("aliased recurrent cache states")
        # Require isolation from committed state, including conv and recurrent.
        orig,_=self.geometry(cache,len(block))
        if any(x.recurrent_states[0].data_ptr()==y.recurrent_states[0].data_ptr()
               or x.conv_states[0].data_ptr()==y.conv_states[0].data_ptr() for x,y in zip(orig,layers)):
            raise ValueError("snapshot did not isolate recurrent state")
        trial.activate_past_recording();sync();snapshot_seconds=time.perf_counter()-t
        records={};t=time.perf_counter()
        with self.record(expected,records,len(block)):
            self.target_calls+=1
            state=self.model(input_ids=torch.tensor([block],device=self.device),
                             past_key_values=trial,use_cache=True,output_hidden_states=True)
        predicted=state.logits[0].argmax(-1).tolist();sync();verification=time.perf_counter()-t
        if state.past_key_values is not trial or set(records)!=set(expected):
            raise RuntimeError("not every recurrent layer recorded its prefix")
        good=accepted_count(block,predicted)
        # Matched causal-recovery ablation: identical recording kernel and
        # verification, but discard the partial trial and replay the prefix.
        # Fully accepted trials retain the normal commit route in both arms.
        if replay_forward is not None and good<len(block):
            boundary=predicted[good-1]
            del state,records,expected,layers,trial,orig
            sync();t=time.perf_counter()
            from experiments.qwen.qwen_v271_verify import sequential
            cache,n,nxt,hidden,replay=sequential(cache,block,replay_forward)
            sync()
            return cache,n,nxt,hidden,dict(calls=1+replay["calls"],snapshots=1,shared_bytes=shared,
                snapshot_seconds=snapshot_seconds,verify_seconds=verification,
                replay_seconds=time.perf_counter()-t,replays=1,replay_tokens=n,
                committed_chunks=1,boundary_rejections=0,verified_tokens=len(block),
                checkpoint_seconds=0.,checkpoint_bytes=total,checkpoint_commits=0,
                replay_tokens_avoided=0,screened_commits=n-1,
                backend_failures=0,numerical_mismatches=int(n!=good or nxt!=boundary))
        t=time.perf_counter()
        # Installed cache API crops convolution/attention; explicitly restore
        # recurrent state, because cache.crop alone does NOT restore it.
        trial.crop(-(len(block)-good))
        for pointer,layer in expected.items():
            layer.recurrent_states[0].copy_(records[pointer][good-1])
            layer.record_past=False
            layer.conv_states[0]=layer.conv_states[0].contiguous()
            if layer.conv_states[0].shape[-1]!=layer.conv_kernel_size[0]:
                raise RuntimeError("convolution crop shape mismatch")
        for old,new in zip(cache.layers,trial.layers):
            if type(old) is self._contract[1] and new.get_seq_length()!=old.get_seq_length()+good:
                raise RuntimeError("attention KV length mismatch after crop")
        hidden=state.hidden_states[-1][0,good-1].detach().float().unsqueeze(0)
        sync();restore=time.perf_counter()-t
        return trial,good,predicted[good-1],hidden,dict(calls=1,snapshots=1,shared_bytes=shared,
            snapshot_seconds=snapshot_seconds,verify_seconds=verification,replay_seconds=0.,
            replays=0,replay_tokens=0,committed_chunks=1,boundary_rejections=0,verified_tokens=len(block),
            checkpoint_seconds=restore,checkpoint_bytes=total,checkpoint_commits=1,
            replay_tokens_avoided=good if good<len(block) else 0)


def profile_checkpoints(model,tok,device,snapshotter,a,checkpointer,forward):
    """Exhaustively test all acceptance outcomes at each short width, compare
    next decisions to *original* sequential target, and time the full trial
    including snapshot and prefix restoration. Unsupported widths fail closed."""
    import torch
    from experiments.qwen.qwen_v24_decode import TargetForward
    ordinary=TargetForward(model,device,True,False)
    rows=[];widths=sorted({w for w in a.profile_widths if 2<=w<=min(a.width,a.checkpoint_max_width)})
    if a.checkpoint_mode=="off" or not widths:return rows
    if not checkpointer.sites or triton is None:
        checkpointer.reason="no supported Triton hook";return rows
    sync=lambda:torch.cuda.synchronize(device)
    texts=("A calibration notebook describes a mechanical process and its measurements. ",
           "A reader considers how different words affect a continuation. ")
    with torch.inference_mode():
        for context in sorted(set(a.profile_contexts)):
            for seed in texts:
                ids=tok(seed,add_special_tokens=False).input_ids
                prompt=(ids*((context+len(ids)-1)//len(ids)))[:context]
                base,pred,_=ordinary(prompt,None,False)
                seq,_=snapshotter.clone(base);truth=[pred[-1]];hidden_truth=[]
                for _ in range(max(widths)+4):
                    seq,p,h=ordinary([truth[-1]],seq,False);truth.append(p[-1]);hidden_truth.append(h)
                for width in widths:
                    # Geometry and recording contract checked before timing.
                    try:
                        _,bytes_needed=checkpointer.geometry(base,width)
                        if getattr(a,"checkpoint_memory_guard",False):
                            free,_=torch.cuda.mem_get_info(device)
                            # Recurrent records plus output/cache temporaries.
                            if free<2*bytes_needed+512*1024**2:
                                raise ValueError(f"checkpoint memory guard: need at least {2*bytes_needed+512*1024**2} free bytes, have {free}")
                    except (ValueError,AttributeError,TypeError) as exc:
                        rows.append(dict(context=context,width=width,mode="checkpoint",accepted=0,exact=False,
                            reason=str(exc),median_seconds=None,p90_seconds=None,samples=0));continue
                    for accepted in range(width):
                        block=list(truth[:width])
                        if accepted<width-1:block[accepted+1]=1 if truth[accepted+1]==0 else 0
                        samples=[];phase=[];exact=True;reason=None;diagnostics={}
                        try:
                            # Warmup compiles one kernel per geometry.
                            if accepted==0:checkpointer.round(base,block)
                            for _ in range(a.profile_repeats):
                                sync();t=time.perf_counter()
                                trial,good,nxt,hidden,metrics=checkpointer.round(base,block)
                                sync();samples.append(time.perf_counter()-t);phase.append(metrics)
                                ok=good==accepted+1 and nxt==truth[good] and block[:good]==truth[:good]
                                if not ok:reason="accepted prefix or next-token mismatch"
                                atol=.04 if a.dtype=="bfloat16" else .002
                                hidden_ok=bool(torch.allclose(hidden,hidden_truth[good-1],atol=atol,rtol=atol))
                                if getattr(a,"collect_precision_diagnostics",False):
                                    diff=(hidden.float()-hidden_truth[good-1].float()).abs()
                                    error=float(diff.max())
                                    if math.isfinite(error):diagnostics["hidden_max_abs_error"]=max(diagnostics.get("hidden_max_abs_error",0),error)
                                    diagnostics["boundary_match"]=diagnostics.get("boundary_match",True) and nxt==truth[good] and good==accepted+1
                                    if nxt!=truth[good]:diagnostics["actual_boundary_id"]=nxt;diagnostics["expected_boundary_id"]=truth[good]
                                if not hidden_ok:reason=reason or "accepted-prefix hidden mismatch"
                                ok=ok and hidden_ok
                                for j in range(3):
                                    trial,p,_=ordinary([nxt],trial,False);nxt=p[-1]
                                    if nxt!=truth[good+j+1]:reason=reason or "cache continuation mismatch"
                                    ok=ok and nxt==truth[good+j+1]
                                # Verify the original cache still predicts its
                                # original next step after every disposable trial.
                                untouched,_=snapshotter.clone(base)
                                _,p,_=ordinary([truth[0]],untouched,False)
                                if p[-1]!=truth[1]:reason=reason or "committed cache mutation"
                                exact=exact and ok and p[-1]==truth[1]
                        except Exception as exc:
                            if "out of memory" in str(exc).lower():raise
                            exact=False;reason=f"{type(exc).__name__}: {str(exc)[:200]}"
                        rows.append(dict(context=context,width=width,mode="checkpoint",accepted=accepted,exact=exact,
                            seed=seed,reason=reason,median_seconds=statistics.median(samples) if samples else None,
                            p90_seconds=percentile(samples) if samples else None,samples=len(samples),
                            phases={k:statistics.median([p[k] for p in phase]) for k in phase[0]} if phase else {},**diagnostics))
                    print(f"V26 checkpoint calibration context={context} width={width} "
                          f"exact={all(x['exact'] for x in rows if x['width']==width)}",flush=True)
    checkpointer.widths={w for w in widths if any(x["width"]==w for x in rows)
                          and all(x["exact"] for x in rows if x["width"]==w)}
    checkpointer.reason="preflight passed" if checkpointer.widths else "no checkpoint width passed"
    return rows


class PrefixCostTable(CostTable):
    """Add checkpoint mode to V24 policy. Conservative worst seed timing."""
    def __init__(self,report,checkpoint=True):
        base=[r for r in report["rounds"] if r["mode"]!="checkpoint"]
        extra=[r for r in report["rounds"] if r["mode"]=="checkpoint"] if checkpoint else []
        bad={r["width"] for r in extra if not r["exact"]}
        merged={}
        for r in extra:
            if r["width"] in bad:continue
            key=(r["context"],r["width"],r["accepted"])
            if key not in merged or merged[key]["p90_seconds"]<r["p90_seconds"]:merged[key]=r
        super().__init__(dict(report,rounds=base+list(merged.values())))
        self.checkpoint_disabled=sorted(bad)
    def choose(self,tokens,survival,context,greedy,query_cost=0.,min_gain=1.05,only_full=False):
        best=None;survival=monotone_survival(survival)
        # Bucket once, as in V24.
        context=next((c for c in self.contexts if c>=context),max(self.contexts,default=0)+1)
        for width in self.widths:
            k=width-1
            if k<1 or k>min(len(tokens),len(survival)):continue
            p=prefix_distribution(survival[:k]);expected=1.+sum(survival[:k])
            for mode in (["full"] if only_full else modes(width)+["checkpoint"]):
                costs=[self.cost(width,mode,i,context) for i in range(k+1)]
                if any(not math.isfinite(c) for c in costs):continue
                total=query_cost+sum(x*c for x,c in zip(p,costs))
                if total<=0:continue
                gain=expected*greedy/total;saved=expected*greedy-total
                if gain>=min_gain and (best is None or saved>best["saved_seconds"]):
                    best=dict(tokens=list(tokens[:k]),survival=survival[:k],mode=mode,gain=gain,
                         saved_seconds=saved,expected_commits=expected,estimated_seconds=total)
        return best
