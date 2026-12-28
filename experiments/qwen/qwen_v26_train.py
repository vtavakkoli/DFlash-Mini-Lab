"""Matched V25 reference vs V26 prefix, shared vocabulary and spectral models."""
import copy
import dataclasses
import time
import json
from pathlib import Path
from experiments.qwen.qwen_v26_corpus import splits as corpus_splits,manifest
from experiments.qwen.qwen_v21_latent import aligned_windows
from experiments.qwen.qwen_v24_train import build_vocab,map_data,calibrate,proposal_latency,calibrate_retrieval,atomic_json
from experiments.qwen.qwen_v25_train import fit_causal
from experiments.qwen.qwen_v25_causal import make_causal
from experiments.qwen.qwen_v26_causal import make_prefix,teacher_rows,prefix_loss,at_risk_mask
from experiments.qwen.qwen_v234_sparse import spectralize_sparse
from experiments.qwen.qwen_v23_spectral import SpectralConfig,freeze_spectral,refresh_spectral,compression_report
from experiments.qwen.run_qwen_v21 import validate,save_checkpoint

SCHEMA="v26-prefix-1"

def collect(model,tok,device,eos,a,encode):
    import torch
    splits=corpus_splits(a.seed,a.corpus_file)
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


def fit_prefix(net,data,a,device,steps,label,free=False):
    import torch
    net.train();rng=torch.Generator().manual_seed(a.seed+17)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    d=data["train"];started=time.monotonic()
    for step in range(1,steps+1):
        ids=torch.randint(len(d["a"]),(a.batch_size,),generator=rng)
        h,anchor,y,si,sp,fh=[d[k][ids].to(device) for k in ("h","a","y","si","sp","future_h")]
        # Keep a teacher-forced trajectory for the prefix surrogate throughout
        # training, even during free-running-heavy fine-tuning.
        mix=a.free_weight if free else a.free_weight*(.25+.75*step/steps)
        opt.zero_grad(set_to_none=True)
        objective,metrics=prefix_loss(net,h,anchor,y,si,sp,fh,a.temperature,a.kd_weight,
            a.hidden_weight,mix,a.survival_weight)
        if not torch.isfinite(objective):raise RuntimeError(f"{label} nonfinite loss")
        objective.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step==1 or step%50==0 or step==steps:
            print(f"{label} {step}/{steps} "+" ".join(f"{k}={float(v):.4f}" for k,v in metrics.items())
                  +f" ETA={(time.monotonic()-started)*(steps-step)/step:.0f}s",flush=True)


def fit_gate(net,d,a,device,label):
    """Fit context/anchor hazards only on held-out calibration windows.
    Precompute the labels once; no target or benchmark tokens at runtime."""
    import torch
    net.eval();risk=[];same=[]
    with torch.inference_mode():
        for i in range(0,len(d["a"]),a.batch_size):
            h,anchor,y=[d[k][i:i+a.batch_size].to(device) for k in ("h","a","y")]
            pred,_,_=net.propose_batch(h,anchor)
            r,_,s=at_risk_mask(pred,y,net.oov);risk.append(r.cpu());same.append(s.cpu())
    risk=torch.cat(risk);same=torch.cat(same)
    opt=torch.optim.AdamW([*net.gate.parameters(),*net.gate_anchor.parameters()],lr=a.lr)
    rng=torch.Generator().manual_seed(a.seed+29);start=time.monotonic()
    for step in range(1,a.calibration_steps+1):
        idx=torch.randint(len(d["a"]),(a.batch_size,),generator=rng)
        h,anchor=[d[k][idx].to(device) for k in ("h","a")]
        r,s=risk[idx].to(device),same[idx].to(device)
        logits=net.gate_logits(h,anchor)
        loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,s.float(),reduction="none")*r).sum()/r.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step==1 or step%50==0 or step==a.calibration_steps:
            print(f"{label} gate {step}/{a.calibration_steps} loss={float(loss.detach()):.4f} ETA={(time.monotonic()-start)*(a.calibration_steps-step)/step:.0f}s",flush=True)


def gate_metrics(net,d,a,device):
    import torch
    n=0;brier=0.;predicted=0.;actual=0.;pfirst=0.;afirst=0.
    with torch.inference_mode():
        for i in range(0,len(d["a"]),a.batch_size):
            h,anchor,y=[d[k][i:i+a.batch_size].to(device) for k in ("h","a","y")]
            pred,_,_=net.propose_batch(h,anchor)
            _,prefix,_=at_risk_mask(pred,y,net.oov)
            gate=net.gate_survival(h,anchor)
            n+=len(y);brier+=float((gate-prefix.float()).square().sum())
            predicted+=float(gate.sum());actual+=float(prefix.sum())
            pfirst+=float(gate[:,0].sum());afirst+=float(prefix[:,0].sum())
    return dict(examples=n,brier=brier/(n*net.horizon),predicted_prefix=predicted/n,actual_prefix=actual/n,
                predicted_first=pfirst/n,actual_first=afirst/n)


def train(model,tok,device,eos,a,encode):
    import torch
    path=Path(a.checkpoint)
    if path.exists() and not a.overwrite_checkpoint:raise FileExistsError(path)
    started=time.monotonic();raw=collect(model,tok,device,eos,a,encode)
    if len(raw["validation"]["anchors"])<a.min_validation_examples:raise ValueError("insufficient independent validation windows")
    vocab=build_vocab(raw,a.shortlist);data=map_data(raw,vocab)
    for name in data:data[name]["future_h"]=raw[name]["future_h"]
    retrieval,train_sequences=calibrate_retrieval(raw["calibration"]["sequences"],raw["train"]["sequences"],a.width)
    del raw
    arch=dict(hidden_size=data["train"]["h"].shape[-1],vocab_size=len(vocab),horizon=a.block,
              dim=a.dim,layers=a.layers,prefix_decay=a.prefix_decay)
    spec=SpectralConfig(a.spectral_block,a.spectral_rank,a.head_output_rank,a.spectral_bits,1.)
    metrics={};nets={}
    for name in ("v25","prefix","shared","sparse"):
        t=time.monotonic();torch.manual_seed(a.seed)
        if name=="v25":
            net=make_causal(**arch).to(device)
            fit_causal(net,data,a,device,a.train_steps,a.hidden_weight,name+"-initial")
            fit_causal(net,data,a,device,a.finetune_steps,a.hidden_weight,name+"-fine",True)
        elif name=="sparse":
            net=spectralize_sparse(initial.to(device),spec,a.sparse_backend)
            fit_prefix(net,data,a,device,a.finetune_steps,name+"-fine",True)
            freeze_spectral(net)
        else:
            net=make_prefix(**arch,teacher=teacher_rows(model,vocab,device) if name=="shared" else None).to(device)
            fit_prefix(net,data,a,device,a.train_steps,name+"-initial")
            if name=="prefix":initial=copy.deepcopy(net).cpu()
            fit_prefix(net,data,a,device,a.finetune_steps,name+"-fine",True)
        calibrate(net,data["calibration"],a,device,name)
        if name!="v25":fit_gate(net,data["calibration"],a,device,name)
        m=validate(net,data["validation"],a.batch_size,device)
        m.update(proposal_latency=proposal_latency(net,data["validation"],device),
                 parameters=sum(p.numel() for p in net.parameters()),training_seconds=time.monotonic()-t)
        if name!="v25":m["gate"]=gate_metrics(net,data["validation"],a,device)
        if name=="sparse":m["compression"]=compression_report(net)
        metrics[name]=m;nets[name]=net.eval()
        print(f"{name} held-out: {json.dumps(m)}",flush=True)
    from experiments.qwen.qwen_v25_kernels import packed_net
    packed,reason=packed_net(nets["sparse"],{k:data["calibration"][k][:16] for k in ("h","a")},device)
    if packed is not None:
        m=validate(packed,data["validation"],a.batch_size,device)
        m.update(proposal_latency=proposal_latency(packed,data["validation"],device),
            gate=gate_metrics(packed,data["validation"],a,device),
            compression={k:v.report() for k,v in (("context",packed.context[1]),("vocabulary",packed.out))})
        metrics["packed"]=m;print(f"packed held-out: {json.dumps(m)}",flush=True)
    print(f"Packed preflight: {reason}",flush=True)
    payload=dict(schema=SCHEMA,model=a.model,requested_revision=getattr(a,"model_revision",None),model_revision=getattr(model.config,"_commit_hash",None),dtype=a.dtype,
        architecture=arch,spectral=dataclasses.asdict(spec),vocab=vocab,validation=metrics,
        weights={name:{k:v.detach().cpu() for k,v in net.state_dict().items()} for name,net in nets.items()},
        training_config=vars(a).copy(),retrieval=retrieval,train_sequences=train_sequences,
        proposal_probe_h=data["calibration"]["h"][:32].clone(),proposal_probe_a=data["calibration"]["a"][:32].clone(),
        corpus=manifest(a.seed,a.corpus_file),
        splits={name:dict(tokens=d["tokens"],prompts=d["prompts"],windows=len(d["a"])) for name,d in data.items()},
        packed_preflight=reason,preparation_seconds=time.monotonic()-started)
    save_checkpoint(path,payload)
    atomic_json(path.with_suffix(".metrics.json"),{k:v for k,v in payload.items() if k not in
        ("weights","vocab","train_sequences","proposal_probe_h","proposal_probe_a")})
    return payload,nets


def load(model,device,a):
    import torch
    p=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if (p["schema"]!=SCHEMA or p["model"]!=a.model or p["model_revision"]!=getattr(model.config,"_commit_hash",None)
        or p.get("requested_revision")!=getattr(a,"model_revision",None)
        or p["dtype"]!=a.dtype or a.width>p["training_config"]["width"]):
        raise ValueError("V26 checkpoint target/schema/dtype/width mismatch")
    nets={}
    for name,weights in p["weights"].items():
        net=make_causal(**p["architecture"]) if name=="v25" else make_prefix(**p["architecture"],
            teacher=teacher_rows(model,p["vocab"],device) if name=="shared" else None)
        if name=="sparse":
            net=spectralize_sparse(net,SpectralConfig(**p["spectral"]),a.sparse_backend,frozen=True,initialize=False)
        net=net.to(device);net.load_state_dict(weights)
        if name=="sparse":refresh_spectral(net)
        nets[name]=net.eval()
    if set(nets)!={"v25","prefix","shared","sparse"}:raise ValueError("V26 checkpoint missing controls")
    return p,nets
