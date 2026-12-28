"""V24 teacher collection, direct distillation and spectral ablations."""
import copy
import dataclasses
import json
import time
from collections import Counter
from pathlib import Path
from experiments.qwen.qwen_v21_latent import prompt_splits, aligned_windows
from experiments.qwen.qwen_v24_direct import make_direct,loss
from experiments.qwen.qwen_v234_sparse import spectralize_sparse
from experiments.qwen.qwen_v23_spectral import SpectralConfig,freeze_spectral,refresh_spectral,compression_report
from experiments.qwen.run_qwen_v21 import validate,save_checkpoint

SCHEMA="v24-direct-1"


def collect(model,tok,device,eos,a,encode):
    import torch
    splits=prompt_splits(a.seed)
    quotas={"train":int(.7*a.teacher_tokens),"calibration":int(.15*a.teacher_tokens)}
    quotas["validation"]=a.teacher_tokens-sum(quotas.values())
    result={}
    started=time.monotonic()
    for name,prompts in splits.items():
        total=0; used=0; h=[]; anchors=[]; futures=[]; soft_ids=[]; soft_probs=[]; sequences=[]
        for q,chat in prompts:
            if total>=quotas[name]:
                break
            ids=encode(q,chat)
            generated=[]; contexts=[]; teacher_i=[]; teacher_p=[]
            count=min(a.teacher_max_new,quotas[name]-total)
            with torch.inference_mode():
                state=model(input_ids=ids,use_cache=True,output_hidden_states=True)
                for _ in range(count):
                    logits=state.logits[0,-1].float()
                    top=logits.topk(min(a.teacher_topk,logits.numel()))
                    logits_t=logits/a.temperature
                    probs=(top.values/a.temperature-logits_t.logsumexp(0)).exp()
                    # Argmax tie policy must agree with the greedy target, not topk.
                    nxt=int(logits.argmax())
                    contexts.append(state.hidden_states[-1][0,-1].float().cpu())
                    teacher_i.append(top.indices.to("cpu",dtype=torch.int32))
                    teacher_p.append(probs.cpu())
                    generated.append(nxt)
                    if nxt in eos or len(generated)==count:
                        break
                    state=model(input_ids=torch.tensor([[nxt]],device=device),
                                past_key_values=state.past_key_values,use_cache=True,output_hidden_states=True)
            # Teacher distributions at positions i+1..i+horizon predict the
            # same future IDs. Only the hidden state BEFORE known anchor i is input.
            for i,anchor,future in aligned_windows(generated,a.block,a.teacher_stride):
                h.append(contexts[i]); anchors.append(anchor); futures.append(future)
                soft_ids.append(torch.stack(teacher_i[i+1:i+1+a.block]))
                soft_probs.append(torch.stack(teacher_p[i+1:i+1+a.block]))
            sequences.append((ids[0].tolist(),generated))
            total+=len(generated); used+=1
            if used%5==0 or total>=quotas[name]:
                print(f"Teacher {name} {total}/{quotas[name]} tokens windows={len(h)} elapsed={time.monotonic()-started:.0f}s",flush=True)
        if total<quotas[name] or not h:
            raise RuntimeError(f"Teacher {name} only collected {total}/{quotas[name]} tokens; increase --teacher-max-new or reduce budget")
        # stack outside inference mode, producing ordinary tensors for backward.
        result[name]=dict(h=torch.stack(h),anchors=anchors,futures=futures,
                          soft_ids=torch.stack(soft_ids),soft_probs=torch.stack(soft_probs),
                          sequences=sequences,tokens=total,prompts=used)
    return result


def map_data(raw,vocab):
    import torch
    mapper={token:i for i,token in enumerate(vocab)}
    oov=len(vocab)
    max_id=max(max(vocab),max(int(d["soft_ids"].max()) for d in raw.values()))
    lut=torch.full((max_id+1,),-1,dtype=torch.long)
    lut[torch.tensor(vocab,dtype=torch.long)]=torch.arange(len(vocab))
    return {name:dict(h=d["h"],a=torch.tensor([mapper.get(x,oov) for x in d["anchors"]]),
                      y=torch.tensor([[mapper.get(t,oov) for t in y] for y in d["futures"]]),
                      si=lut[d["soft_ids"].long()],sp=d["soft_probs"],
                      tokens=d["tokens"],prompts=d["prompts"]) for name,d in raw.items()}


def build_vocab(raw,limit):
    # Train-only hard labels/anchors; include alternative teacher top-k IDs
    # after hard labels. This broadens KD support without validation leakage.
    train=raw["train"]
    counts=Counter(train["anchors"])
    for row in train["futures"]:
        counts.update(row)
    vocab=[x for x,_ in counts.most_common(limit)]
    if len(vocab)<limit:
        import torch
        ids=train["soft_ids"].reshape(-1).long()
        uniq,counts=torch.unique(ids,return_counts=True)
        ranked=uniq[counts.argsort(descending=True)].tolist()
        seen=set(vocab)
        vocab.extend(x for x in ranked if x not in seen)
    return vocab[:limit]


def fit(net,data,a,device,steps,alpha,label):
    import torch
    net.train()
    gen=torch.Generator().manual_seed(a.seed+17)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    d=data["train"]; started=time.monotonic()
    for step in range(1,steps+1):
        ids=torch.randint(len(d["a"]),(a.batch_size,),generator=gen)
        h,anchor,y,si,sp=[d[key][ids].to(device) for key in ("h","a","y","si","sp")]
        opt.zero_grad(set_to_none=True)
        objective,ce,kd=loss(net,h,anchor,y,si,sp,a.temperature,alpha)
        if not torch.isfinite(objective):
            raise RuntimeError(f"{label} nonfinite train loss")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step==1 or step%50==0 or step==steps:
            print(f"{label} Train {step}/{steps} CE={float(ce):.4f} KD={float(kd):.4f} ETA={(time.monotonic()-started)*(steps-step)/step:.0f}s",flush=True)


def calibrate(net,d,a,device,label):
    import torch
    net.eval()
    gen=torch.Generator().manual_seed(a.seed+19)
    opt=torch.optim.AdamW(net.accept.parameters(),lr=a.lr)
    started=time.monotonic()
    for step in range(1,a.calibration_steps+1):
        ids=torch.randint(len(d["a"]),(a.batch_size,),generator=gen)
        h,anchor,y=[d[k][ids].to(device) for k in ("h","a","y")]
        with torch.no_grad():
            candidate,features,aux=net.propose_batch(h,anchor)
            same=(candidate==y)&(candidate!=net.oov)&(y!=net.oov)
            prefix=same.long().cumprod(-1).bool()
            at_risk=torch.cat((torch.ones_like(prefix[:,:1]),prefix[:,:-1]),dim=-1)
        raw=torch.nn.functional.binary_cross_entropy_with_logits(net.hazards(features,aux),same.float(),reduction="none")
        objective=(raw*at_risk).sum()/at_risk.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        objective.backward(); opt.step()
        if step==1 or step%50==0 or step==a.calibration_steps:
            print(f"{label} Calibrate {step}/{a.calibration_steps} loss={float(objective.detach()):.4f} ETA={(time.monotonic()-started)*(a.calibration_steps-step)/step:.0f}s",flush=True)


def proposal_latency(net,d,device,repeats=30):
    import torch,statistics
    h=d["h"][:1].to(device); a=d["a"][:1].to(device)
    def run():
        ids,f,aux=net.propose_batch(h,a)
        return ids.tolist(),net.survival(f,aux).tolist()
    with torch.inference_mode():
        for _ in range(5):run()
        values=[]
        for _ in range(repeats):
            torch.cuda.synchronize(device); t=time.perf_counter(); run(); torch.cuda.synchronize(device)
            values.append(time.perf_counter()-t)
    return dict(median_ms=1000*statistics.median(values),p90_ms=1000*sorted(values)[int(.9*(len(values)-1))],samples=repeats)


def calibrate_retrieval(sequences,train_sequences,width):
    """Estimate survival with independent teacher calibration sequences,
    including candidate availability/censoring per prefix position."""
    from experiments.qwen.run_qwen_v15 import Drafter
    from experiments.qwen.run_qwen_v20 import EvidenceIndex,Config
    from collections import defaultdict
    drafter=Drafter()
    for prompt,generated in train_sequences:
        drafter.observe(prompt+generated)
    counts=defaultdict(lambda:dict(at_risk=[0]*(width-1),prefix=[0]*(width-1),queries=0))
    c=Config(width=width)
    for prompt,generated in sequences:
        history=list(prompt); index=EvidenceIndex(history)
        for i,anchor in enumerate(generated):
            future=generated[i+1:i+width]
            if future:
                cand=index.evidence(anchor,len(future),c.min_match,1)
                candidates=[("local_strong" if cand.strong(c) else "local_weak",cand.tokens),
                            ("ngram",drafter.propose(history[-7:]+[anchor],len(future)))]
                for source,tokens in candidates:
                    if not tokens:continue
                    record=counts[source]; record["queries"]+=1
                    still=True
                    for j,(guess,truth) in enumerate(zip(tokens,future)):
                        record["at_risk"][j]+=1
                        still=still and guess==truth
                        record["prefix"][j]+=int(still)
            history.append(anchor);index.extend([anchor])
    # Store immutable primitive statistics and training sequences for identical
    # retrieval across all evaluation GPUs. Calibration prompts are not training.
    return dict(counts),train_sequences


def train(model,tok,device,eos,a,encode):
    import torch
    path=Path(a.checkpoint)
    if path.exists() and not a.overwrite_checkpoint:
        raise FileExistsError(f"{path} exists; use --reuse-checkpoint or --overwrite-checkpoint")
    start=time.monotonic()
    raw=collect(model,tok,device,eos,a,encode)
    if len(raw["validation"]["anchors"])<a.min_validation_examples:
        raise ValueError(f"Only {len(raw['validation']['anchors'])} validation windows")
    vocab=build_vocab(raw,a.shortlist)
    data=map_data(raw,vocab)
    retrieval,train_sequences=calibrate_retrieval(raw["calibration"]["sequences"],raw["train"]["sequences"],a.width)
    soft_mass={name:float((d["sp"]*(d["si"]>=0)).sum(-1).mean()) for name,d in data.items()}
    del raw
    arch=dict(hidden_size=data["train"]["h"].shape[-1],vocab_size=len(vocab),horizon=a.block,
              dim=a.dim,layers=a.layers,prefix_decay=a.prefix_decay)
    spec=SpectralConfig(a.spectral_block,a.spectral_rank,a.head_output_rank,a.spectral_bits,1.)
    torch.manual_seed(a.seed)
    source=make_direct(**arch).to(device)
    nets={}; metrics={}
    for name,alpha in (("hard",0.),("dense",a.kd_weight)):
        net=copy.deepcopy(source)
        started=time.monotonic()
        fit(net,data,a,device,a.train_steps,alpha,name+"-initial")
        if name=="dense":
            sparse=copy.deepcopy(net)
            sparse=spectralize_sparse(sparse,spec,a.sparse_backend)
        fit(net,data,a,device,a.finetune_steps,alpha,name+"-fine")
        calibrate(net,data["calibration"],a,device,name)
        metrics[name]=validate(net,data["validation"],a.batch_size,device)
        metrics[name].update(proposal_latency=proposal_latency(net,data["validation"],device),
            checkpoint_tensor_bytes=sum(t.numel()*t.element_size() for t in net.state_dict().values()),
            training_seconds=time.monotonic()-started)
        nets[name]=net.eval()
        print(f"{name} held-out: {json.dumps(metrics[name])}",flush=True)
    started=time.monotonic()
    fit(sparse,data,a,device,a.finetune_steps,a.kd_weight,"sparse-fine")
    freeze_spectral(sparse)
    calibrate(sparse,data["calibration"],a,device,"sparse")
    metrics["sparse"]=validate(sparse,data["validation"],a.batch_size,device)
    metrics["sparse"].update(proposal_latency=proposal_latency(sparse,data["validation"],device),
        checkpoint_tensor_bytes=sum(t.numel()*t.element_size() for t in sparse.state_dict().values()),
        training_seconds=time.monotonic()-started,compression=compression_report(sparse))
    nets["sparse"]=sparse.eval()
    print(f"sparse held-out: {json.dumps(metrics['sparse'])}",flush=True)
    payload=dict(schema=SCHEMA,model=a.model,model_revision=getattr(model.config,"_commit_hash",None),dtype=a.dtype,
        architecture=arch,spectral=dataclasses.asdict(spec),vocab=vocab,validation=metrics,
        weights={name:{k:v.detach().cpu() for k,v in net.state_dict().items()} for name,net in nets.items()},
        training_config=vars(a).copy(),retrieval=retrieval,train_sequences=train_sequences,
        proposal_probe_h=data["calibration"]["h"][:1].clone(),
        proposal_probe_a=data["calibration"]["a"][:1].clone(),
        splits={name:dict(tokens=d["tokens"],prompts=d["prompts"],windows=len(d["a"])) for name,d in data.items()},
        teacher_selected_mass=soft_mass,preparation_seconds=time.monotonic()-start)
    save_checkpoint(path,payload)
    report={k:v for k,v in payload.items() if k not in ("weights","vocab","train_sequences","proposal_probe_h","proposal_probe_a")}
    p=path.with_suffix(".metrics.json")
    atomic_json(p,report)
    return payload,nets


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def load(model,device,a):
    import torch
    payload=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if (payload["schema"]!=SCHEMA or payload["model"]!=a.model or
        payload["model_revision"]!=getattr(model.config,"_commit_hash",None) or payload["dtype"]!=a.dtype):
        raise ValueError("V24 checkpoint target/schema/dtype mismatch")
    if a.width>payload["training_config"]["width"]:
        raise ValueError("evaluation width exceeds retrieval calibration width")
    nets={}
    for name,weights in payload["weights"].items():
        net=make_direct(**payload["architecture"])
        if name=="sparse":
            net=spectralize_sparse(net,SpectralConfig(**payload["spectral"]),a.sparse_backend,
                                   frozen=True,initialize=False)
        net=net.to(device)
        net.load_state_dict(weights)
        if name=="sparse":refresh_spectral(net)
        nets[name]=net.eval()
    if set(nets)!={"hard","dense","sparse"}:
        raise ValueError("V24 checkpoint missing matched controls")
    return payload,nets
