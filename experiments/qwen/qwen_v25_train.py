"""V25 training with matched parallel control and causal distillation."""
import copy
import dataclasses
import time
import json
from pathlib import Path
from experiments.qwen.qwen_v25_corpus import splits as corpus_splits,manifest
from experiments.qwen.qwen_v21_latent import aligned_windows
from experiments.qwen.qwen_v24_train import (build_vocab,map_data,fit,calibrate,proposal_latency,
                            calibrate_retrieval,atomic_json)
from experiments.qwen.qwen_v24_direct import make_direct
from experiments.qwen.qwen_v25_causal import make_causal,causal_loss
from experiments.qwen.qwen_v234_sparse import spectralize_sparse
from experiments.qwen.qwen_v23_spectral import SpectralConfig,freeze_spectral,refresh_spectral,compression_report
from experiments.qwen.run_qwen_v21 import validate,save_checkpoint

SCHEMA="v25-causal-1"

def collect(model,tok,device,eos,a,encode):
    import torch
    splits=corpus_splits(a.seed)
    quotas={"train":int(.7*a.teacher_tokens),"calibration":int(.15*a.teacher_tokens)}
    quotas["validation"]=a.teacher_tokens-sum(quotas.values())
    result={}
    import inspect
    last_logits={"logits_to_keep":1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    started=time.monotonic()
    for name,prompts in splits.items():
        total=0; used=0; h=[]; anchors=[]; futures=[]; soft_ids=[]; soft_probs=[]; future_h=[]; sequences=[]
        for q,chat in prompts:
            if total>=quotas[name]:
                break
            ids=encode(q,chat)
            generated=[]; contexts=[]; teacher_i=[]; teacher_p=[]
            count=min(a.teacher_max_new,quotas[name]-total)
            with torch.inference_mode():
                state=model(input_ids=ids,use_cache=True,output_hidden_states=True,**last_logits)
                for _ in range(count):
                    logits=state.logits[0,-1].float()
                    top=logits.topk(min(a.teacher_topk,logits.numel()))
                    logits_t=logits/a.temperature
                    probs=(top.values/a.temperature-logits_t.logsumexp(0)).exp()
                    # Argmax tie policy must agree with the greedy target, not topk.
                    nxt=int(logits.argmax())
                    contexts.append(state.hidden_states[-1][0,-1].to(device="cpu",dtype=torch.float16))
                    teacher_i.append(top.indices.to("cpu",dtype=torch.int32))
                    teacher_p.append(probs.cpu())
                    generated.append(nxt)
                    if nxt in eos or len(generated)==count:
                        break
                    state=model(input_ids=torch.tensor([[nxt]],device=device),
                                past_key_values=state.past_key_values,use_cache=True,output_hidden_states=True,**last_logits)
            # Teacher distributions at positions i+1..i+horizon predict the
            # same future IDs. Only the hidden state BEFORE known anchor i is input.
            for i,anchor,future in aligned_windows(generated,a.block,a.teacher_stride):
                h.append(contexts[i]); anchors.append(anchor); futures.append(future)
                soft_ids.append(torch.stack(teacher_i[i+1:i+1+a.block]))
                soft_probs.append(torch.stack(teacher_p[i+1:i+1+a.block]))
                future_h.append(torch.stack(contexts[i+1:i+1+a.block]))
            sequences.append((ids[0].tolist(),generated))
            total+=len(generated); used+=1
            if used%5==0 or total>=quotas[name]:
                print(f"Teacher {name} {total}/{quotas[name]} tokens windows={len(h)} elapsed={time.monotonic()-started:.0f}s",flush=True)
        if total<quotas[name] or not h:
            raise RuntimeError(f"Teacher {name} only collected {total}/{quotas[name]} tokens; increase --teacher-max-new or reduce budget")
        # stack outside inference mode, producing ordinary tensors for backward.
        result[name]=dict(h=torch.stack(h),anchors=anchors,futures=futures,
                          soft_ids=torch.stack(soft_ids),soft_probs=torch.stack(soft_probs),future_h=torch.stack(future_h),
                          sequences=sequences,tokens=total,prompts=used)
    return result


def fit_causal(net,data,a,device,steps,hidden_weight,label,free=False):
    import torch
    net.train()
    rng=torch.Generator().manual_seed(a.seed+17)
    rollout_rng=torch.Generator(device=device).manual_seed(a.seed+18)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    d=data["train"];started=time.monotonic()
    for step in range(1,steps+1):
        ids=torch.randint(len(d["a"]),(a.batch_size,),generator=rng)
        h,anchor,y,si,sp,fh=[d[k][ids].to(device) for k in ("h","a","y","si","sp","future_h")]
        # Scheduled sampling decays to fully free-running; fine-tuning is
        # entirely free-running to expose the model to its own errors.
        ratio=0. if free else a.teacher_force*max(0.,1-step/steps)
        opt.zero_grad(set_to_none=True)
        objective,ce,kd,hs=causal_loss(net,h,anchor,y,si,sp,fh,a.temperature,
            a.kd_weight,hidden_weight,ratio,rollout_rng)
        if not torch.isfinite(objective):raise RuntimeError(f"{label} nonfinite loss")
        objective.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step==1 or step%50==0 or step==steps:
            print(f"{label} {step}/{steps} CE={float(ce):.4f} KD={float(kd):.4f} hidden={float(hs):.4f} "
                  f"teacher_ratio={ratio:.3f} ETA={(time.monotonic()-started)*(steps-step)/step:.0f}s",flush=True)


def train(model,tok,device,eos,a,encode):
    import torch
    path=Path(a.checkpoint)
    if path.exists() and not a.overwrite_checkpoint:raise FileExistsError(path)
    started=time.monotonic()
    raw=collect(model,tok,device,eos,a,encode)
    if len(raw["validation"]["anchors"])<a.min_validation_examples:
        raise ValueError("Insufficient independent validation windows")
    vocab=build_vocab(raw,a.shortlist);data=map_data(raw,vocab)
    for name in data:data[name]["future_h"]=raw[name]["future_h"]
    retrieval,train_sequences=calibrate_retrieval(raw["calibration"]["sequences"],raw["train"]["sequences"],a.width)
    del raw
    arch=dict(hidden_size=data["train"]["h"].shape[-1],vocab_size=len(vocab),horizon=a.block,
              dim=a.dim,layers=a.layers,prefix_decay=a.prefix_decay)
    spec=SpectralConfig(a.spectral_block,a.spectral_rank,a.head_output_rank,a.spectral_bits,1.)
    metrics={};nets={}
    for name in ("parallel","causal_logits","causal","sparse"):
        t=time.monotonic()
        torch.manual_seed(a.seed)
        if name=="parallel":
            net=make_direct(**arch).to(device)
            fit(net,data,a,device,a.train_steps,a.kd_weight,name+"-initial")
            fit(net,data,a,device,a.finetune_steps,a.kd_weight,name+"-fine")
        elif name=="sparse":
            # QAT branch starts from the same pretrained causal weights; dense
            # branch has an equally long free-running fine-tune.
            net=spectralize_sparse(initial.to(device),spec,a.sparse_backend)
            fit_causal(net,data,a,device,a.finetune_steps,a.hidden_weight,name+"-fine",True)
            freeze_spectral(net)
        else:
            net=make_causal(**arch).to(device)
            weight=a.hidden_weight if name=="causal" else 0.
            fit_causal(net,data,a,device,a.train_steps,weight,name+"-initial")
            if name=="causal":initial=copy.deepcopy(net).cpu()
            fit_causal(net,data,a,device,a.finetune_steps,weight,name+"-fine",True)
        calibrate(net,data["calibration"],a,device,name)
        metric=validate(net,data["validation"],a.batch_size,device)
        metric.update(proposal_latency=proposal_latency(net,data["validation"],device),
            parameters=sum(p.numel() for p in net.parameters()),training_seconds=time.monotonic()-t)
        if name=="sparse":metric["compression"]=compression_report(net)
        metrics[name]=metric;nets[name]=net.eval()
        print(f"{name} held-out: {json.dumps(metric)}",flush=True)
    # Packed and CSR use identical checkpoint weights; test actual rollout
    # agreement, latency and independent held-out prefix metrics.
    from experiments.qwen.qwen_v25_kernels import packed_net
    packed,reason=packed_net(nets["sparse"],{k:data["calibration"][k][:16] for k in ("h","a")},device)
    if packed is not None:
        m=validate(packed,data["validation"],a.batch_size,device)
        m.update(proposal_latency=proposal_latency(packed,data["validation"],device),
                 compression={k:v.report() for k,v in (("context",packed.context[1]),("vocabulary",packed.out))})
        metrics["packed"]=m
        print(f"packed held-out: {json.dumps(m)}",flush=True)
    print(f"Packed preflight: {reason}",flush=True)
    payload=dict(schema=SCHEMA,model=a.model,model_revision=getattr(model.config,"_commit_hash",None),dtype=a.dtype,
        architecture=arch,spectral=dataclasses.asdict(spec),vocab=vocab,validation=metrics,
        weights={name:{k:v.detach().cpu() for k,v in net.state_dict().items()} for name,net in nets.items()},
        training_config=vars(a).copy(),retrieval=retrieval,train_sequences=train_sequences,
        proposal_probe_h=data["calibration"]["h"][:16].clone(),proposal_probe_a=data["calibration"]["a"][:16].clone(),
        corpus=manifest(a.seed),splits={name:dict(tokens=d["tokens"],prompts=d["prompts"],windows=len(d["a"]))
            for name,d in data.items()},packed_preflight=reason,preparation_seconds=time.monotonic()-started)
    save_checkpoint(path,payload)
    atomic_json(path.with_suffix(".metrics.json"),{k:v for k,v in payload.items() if k not in
        ("weights","vocab","train_sequences","proposal_probe_h","proposal_probe_a")})
    return payload,nets


def load(model,device,a):
    import torch
    payload=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if (payload["schema"]!=SCHEMA or payload["model"]!=a.model or
        payload["model_revision"]!=getattr(model.config,"_commit_hash",None) or payload["dtype"]!=a.dtype
        or a.width>payload["training_config"]["width"]):
        raise ValueError("V25 checkpoint target/schema/dtype/width mismatch")
    nets={}
    for name,weights in payload["weights"].items():
        net=(make_direct if name=="parallel" else make_causal)(**payload["architecture"])
        if name=="sparse":
            net=spectralize_sparse(net,SpectralConfig(**payload["spectral"]),a.sparse_backend,
                                   frozen=True,initialize=False)
        net=net.to(device);net.load_state_dict(weights)
        if name=="sparse":refresh_spectral(net)
        nets[name]=net.eval()
    if set(nets)!={"parallel","causal_logits","causal","sparse"}:raise ValueError("V25 checkpoint missing controls")
    return payload,nets
