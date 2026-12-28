"""V27.1 predictor improvement: teacher-head GRU, early-prefix margin loss,
EOS-aware diverse teacher bank, low-repetition window sampling, held-out audit.
No final evaluation prompt is used to train, calibrate or select the drafter.
"""
import argparse
import collections
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from experiments.qwen.qwen_v26_causal import make_prefix,teacher_rows,at_risk_mask
from experiments.qwen.qwen_v24_direct import coarse_kd
from experiments.qwen.qwen_v27_train import Bank
from experiments.qwen.qwen_v26_corpus import splits,normalized
from experiments.qwen.qwen_v26_scale_corpus import records
from experiments.qwen.qwen_v272_cases import cases,case_digest,quality_starts,fast_cases
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.run_qwen_v21 import save_checkpoint

SCHEMA="v271-shared-prefix-2"


def corpus(seed,path=None):
    """Topic/document-grouped split, interleaved authored formats. Exact
    normalized duplicate and held-out substring exclusions, not a semantic
    overlap guarantee. External input is an optional authorized local JSONL."""
    from experiments.qwen.qwen_v27_train import evaluation_cases
    from experiments.qwen.qwen_v27_verify import CALIBRATION
    blocked={normalized(q) for _,q,_ in cases("confirmation")+cases("longform")+
             evaluation_cases("pilot")+evaluation_cases("confirmation")}
    from experiments.qwen.run_qwen_v271 import TRAIN,CAL
    from experiments.qwen.qwen_v26_scale_oracle import oracle_cases
    from experiments.qwen.run_qwen_v15 import PROMPTS
    blocked.update(normalized(q) for q in (*CALIBRATION,*TRAIN,*CAL,*PROMPTS))
    blocked.update(normalized(q) for _,q,_ in fast_cases()+oracle_cases())
    out=splits(seed,path)
    train_examples=records()
    extra={k:[] for k in out};seen=set()
    for key in out:
        kept=[]
        for q,chat in out[key]:
            s=normalized(q)
            if s not in seen and not any(b in s for b in blocked):
                kept.append((q,chat));seen.add(s)
        out[key]=kept
    for item in train_examples:
        key=normalized(item["text"])
        if key in seen or any(b in key for b in blocked):continue
        n=int(hashlib.sha256(f"{seed}:{item['document_id']}".encode()).hexdigest()[:14],16)%100
        name="train" if n<70 else "calibration" if n<85 else "validation"
        extra[name].append((item["text"],item["chat"]));seen.add(key)
    rng=random.Random(seed+932)
    for name in out:
        rng.shuffle(extra[name])
        a,b=out[name],extra[name]
        out[name]=[v[i] for i in range(max(len(a),len(b))) for v in (a,b) if i<len(v)]
    return out


def shortlist(train,limit,vocab_size,eos):
    import torch
    # True-token frequency first, then teacher alternatives (rare lexical
    # candidates), finally explicitly include EOS. Never use validation IDs.
    counts=torch.bincount(train.tokens.long(),minlength=vocab_size)
    ranked=torch.argsort(counts,descending=True,stable=True)
    vocab=list(dict.fromkeys(int(i) for i in sorted(eos) if 0<=i<vocab_size))
    vocab.extend(int(i) for i in ranked[counts[ranked]>0].tolist() if i not in eos)
    vocab=vocab[:limit]
    if len(vocab)<limit:
        seen=set(vocab)
        alt=torch.bincount(train.soft_ids.long().flatten(),minlength=vocab_size)
        order=torch.argsort(alt,descending=True,stable=True)
        for t in order[alt[order]>0].tolist():
            if t not in seen:vocab.append(t);seen.add(t)
            if len(vocab)>=limit:break
    return vocab


def collect(model,tok,device,eos,a,encode):
    import torch
    prompts=corpus(a.seed,a.natural_jsonl)
    quotas={"train":int(.7*a.teacher_tokens),"calibration":int(.15*a.teacher_tokens)}
    quotas["validation"]=a.teacher_tokens-sum(quotas.values())
    banks={};metadata={};started=time.monotonic()
    for name,items in prompts.items():
        total=0;rows=[];quality=[];offset=0;next_report=512
        for q,chat in items:
            if total>=quotas[name]:break
            ids=encode(q,chat);tokens=[];hidden=[];si=[];sp=[]
            count=min(a.teacher_max_new,quotas[name]-total)
            with torch.inference_mode():
                state=model(input_ids=ids,use_cache=True,output_hidden_states=True)
                for _ in range(count):
                    logits=state.logits[0,-1].float()
                    top=logits.topk(min(a.teacher_topk,logits.numel()))
                    nxt=int(logits.argmax())
                    hidden.append(state.hidden_states[-1][0,-1].detach().to("cpu",dtype=torch.float32))
                    si.append(top.indices.to("cpu",dtype=torch.int32))
                    sp.append((top.values/a.temperature-(logits/a.temperature).logsumexp(0)).exp().to("cpu",dtype=torch.float32))
                    tokens.append(nxt);total+=1
                    if total>=next_report or total==quotas[name]:
                        t=time.monotonic()-started
                        print(f"Teacher {name} {total}/{quotas[name]} tokens elapsed={t:.0f}s",flush=True);next_report=total+512
                    if nxt in eos or len(tokens)==count:break
                    state=model(input_ids=torch.tensor([[nxt]],device=device),past_key_values=state.past_key_values,
                                use_cache=True,output_hidden_states=True)
            quality.extend(offset+j for j in quality_starts(tokens,a.horizon,a.teacher_stride,a.max_train_repeat))
            offset+=len(tokens)
            rows.append(dict(tokens=torch.tensor(tokens,dtype=torch.int32),hidden=torch.stack(hidden),
                             soft_ids=torch.stack(si),soft_probs=torch.stack(sp)))
        if total!=quotas[name]:raise ValueError(f"{name} teacher budget {total}/{quotas[name]}; lower --teacher-tokens or provide more documents")
        bank=Bank(rows,a.horizon,a.teacher_stride);all_windows=len(bank)
        quality_set=set(quality)
        bank.quality_indices=[i for i,v in enumerate(bank.refs.tolist()) if v in quality_set]
        if name!="validation":
            if not quality:raise ValueError(f"no non-repetitive {name} windows")
            bank.refs=bank.refs[torch.tensor(bank.quality_indices,dtype=torch.long)]
        banks[name]=bank
        metadata[name]=dict(tokens=total,prompts=len(rows),all_windows=all_windows,quality_windows=len(quality))
        print(f"Teacher {name} complete: {metadata[name]}",flush=True)
    vsize=model.get_output_embeddings().weight.shape[0]
    vocab=shortlist(banks["train"],min(a.shortlist,vsize),vsize,eos)
    for bank in banks.values():bank.bind(vocab,vsize)
    meta=dict(split_sha256=hashlib.sha256(json.dumps(prompts,sort_keys=True).encode()).hexdigest(),
              external_sha256=hashlib.sha256(Path(a.natural_jsonl).read_bytes()).hexdigest() if a.natural_jsonl else None,
              confirmation_sha256=case_digest("confirmation"),longform_sha256=case_digest("longform"),
              splits=metadata,shortlist=len(vocab),max_train_repeat=a.max_train_repeat,
              note="Teacher-generated continuations; EOS stopped; train/calibration windows filtered; validation retains all windows.")
    return banks,vocab,vsize,meta


def loss(net,h,anchor,y,si,sp,fh,a,free_weight):
    """Same causal prefix-survival model; strengthen first decisions with
    explicit wrong-class margin and teacher hidden-scale distillation."""
    import torch
    import torch.nn.functional as F
    k=y.shape[1];forced,ff,_=net.rollout(h,anchor,y,1.,steps=k)
    free,xf,pred=net.rollout(h,anchor,steps=k)
    risk,prefix,_=at_risk_mask(pred,y,net.oov)
    def terms(logits,x,mask):
        ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
        kd=coarse_kd(logits,si,sp,a.temperature)
        pred_h=net.hidden_head(x).float()
        scale=fh.float().square().mean(-1,keepdim=True).sqrt().clamp_min(.01)
        hidden=1-F.cosine_similarity(pred_h,fh.float(),dim=-1)
        hidden=hidden+.25*F.smooth_l1_loss(pred_h/scale,fh.float()/scale,reduction="none").mean(-1)
        # Top two is enough to identify the strongest non-label competitor.
        top=logits.topk(2,-1);gold=logits.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        wrong=torch.where(top.indices[...,0]==y,top.values[...,1],top.values[...,0])
        margin=F.relu(a.rank_margin-gold+wrong)*(y!=net.oov)
        weight=net.prefix_weights[:k]*mask.float()
        front=weight*(torch.arange(k,device=y.device)<4).float()
        def avg(v,w=weight):return (v*w).sum()/w.sum().clamp_min(1.)
        return ((1-a.kd_weight)*avg(ce)+a.kd_weight*a.temperature**2*avg(kd)
                +a.hidden_weight*avg(hidden)+a.rank_weight*avg(margin,front))
    p=forced.float().log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1).exp()
    soft=(p*(y!=net.oov)).cumprod(-1).sum(-1).mean()
    total=(1-free_weight)*terms(forced,ff,torch.ones_like(risk))+free_weight*terms(free,xf,risk)-a.survival_weight*soft
    return total,dict(actual_prefix=float(prefix.sum(-1).float().mean()),first_token=float(prefix[:,0].float().mean()),soft_prefix=float(soft.detach()),horizon=k)


def training_horizon(step,total,horizon,rng):
    # Short useful horizons receive most updates, unlike a 32-token-only
    # curriculum. The full recurrent rollout remains trained and tested.
    if step<=max(1,total//10):return min(3,horizon)
    choices=[1,3,7,15,horizon];weights=[.15,.20,.35,.20,.10]
    return min(horizon,rng.choices(choices,weights=weights,k=1)[0])


def fit(net,banks,a,device):
    import torch
    rng=torch.Generator().manual_seed(a.seed+17);chooser=random.Random(a.seed+29)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    total=a.train_steps+a.finetune_steps;started=time.monotonic();net.train()
    for step in range(1,total+1):
        k=training_horizon(step,total,a.horizon,chooser)
        # Extra free-running emphasis after the initial supervised phase.
        weight=a.free_weight if step>a.train_steps else a.free_weight*.5
        idx=torch.randint(len(banks["train"]),(a.batch_size,),generator=rng)
        value,metrics=loss(net,*banks["train"].batch(idx,k,device),a,weight)
        if not torch.isfinite(value):raise RuntimeError("nonfinite loss")
        opt.zero_grad(set_to_none=True);value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step==1 or step%50==0 or step==total:
            print(f"Train {step}/{total} loss={float(value.detach()):.4f} {metrics} ETA={(time.monotonic()-started)*(total-step)/step:.0f}s",flush=True)
    net.eval()
    opt=torch.optim.AdamW([*net.accept.parameters(),*net.gate.parameters(),*net.gate_anchor.parameters()],lr=a.lr)
    bank=banks["calibration"];started=time.monotonic()
    for step in range(1,a.calibration_steps+1):
        idx=torch.randint(len(bank),(a.batch_size,),generator=rng);h,anchor,y=bank.batch(idx,a.horizon,device,False)
        with torch.no_grad():p,f,u=net.propose_batch(h,anchor);risk,_,same=at_risk_mask(p,y,net.oov)
        value=0.
        for logit in (net.hazards(f,u),net.gate_logits(h,anchor)):
            terms=torch.nn.functional.binary_cross_entropy_with_logits(logit,same.float(),reduction="none")
            value=value+(terms*risk).sum()/risk.sum().clamp_min(1.)
        opt.zero_grad(set_to_none=True);value.backward();opt.step()
        if step==1 or step%50==0 or step==a.calibration_steps:
            print(f"Calibrate {step}/{a.calibration_steps} loss={float(value.detach()):.4f} ETA={(time.monotonic()-started)*(a.calibration_steps-step)/step:.0f}s",flush=True)


def validation_indices(bank,limit,seed):
    rng=random.Random(seed+417)
    sample=sorted(rng.sample(range(len(bank)),min(limit,len(bank))))
    return sample


def evaluate(net,vocab,bank,indices,vsize,a,device):
    """Same raw teacher windows for old and improved model, independent of
    their vocabulary mapping. Report unconditional and low-repetition strata."""
    import torch
    mapping=torch.full((vsize,),len(vocab),dtype=torch.long)
    mapping[torch.tensor(vocab,dtype=torch.long)]=torch.arange(len(vocab))
    raw=mapping[bank.tokens.long()];quality=set(bank.quality_indices)
    out={key:dict(n=0,match=0,coverage=0,prefix=torch.zeros(a.horizon),brier=0.,gate_brier=0.)
         for key in ("all","low_repetition")}
    with torch.inference_mode():
        for j in range(0,len(indices),a.batch_size):
            ix=indices[j:j+a.batch_size];i=bank.refs[ix]
            h,anchor,y=bank.hidden[i].float().to(device),raw[i].to(device),raw[i[:,None]+torch.arange(1,a.horizon+1)].to(device)
            p,f,u=net.propose_batch(h,anchor);_,prefix,same=at_risk_mask(p,y,net.oov)
            prob=net.survival(f,u);gate=net.gate_survival(h,anchor)
            for key,selected in (("all",list(range(len(ix)))),("low_repetition",[k for k,v in enumerate(ix) if v in quality])):
                if not selected:continue
                q=out[key];q["n"]+=len(selected)
                q["match"]+=int(same[selected].sum());q["coverage"]+=int((y[selected]!=net.oov).sum())
                q["prefix"]+=prefix[selected].sum(0).cpu()
                q["brier"]+=float((prob[selected]-prefix[selected].float()).square().sum())
                q["gate_brier"]+=float((gate[selected]-prefix[selected].float()).square().sum())
            if j and j%(a.batch_size*100)==0:print(f"Validation {j}/{len(indices)}",flush=True)
    result={}
    for key,m in out.items():
        n=m["n"]
        if not n:result[key]=dict(examples=0);continue
        s=m["prefix"]/n
        result[key]=dict(examples=n,token_agreement=m["match"]/(n*a.horizon),shortlist_coverage=m["coverage"]/(n*a.horizon),
            first_token_agreement=float(s[0]),mean_accepted_prefix=float(s.sum()),
            mean_prefix_16=float(s[:16].sum()),survival_empirical=s.tolist(),
            survival_brier=m["brier"]/(n*a.horizon),gate_brier=m["gate_brier"]/(n*a.horizon))
    return result


def load(model,device,a):
    import torch
    p=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if p.get("schema")!=SCHEMA:
        from experiments.qwen.qwen_v27_train import load as old
        # The existing loader performs all metadata checks.
        del p
        return old(model,device,a)
    if (p["model"],p["dtype"],p["requested_revision"],p["model_revision"],p["architecture"]["horizon"],p["training_config"]["seed"])!=(
        a.model,a.dtype,a.model_revision,getattr(model.config,"_commit_hash",None),a.horizon,a.seed):
        raise ValueError("improved checkpoint model/revision/dtype/horizon/seed mismatch")
    from experiments.qwen.run_qwen_v272 import resolved_revision
    actual=resolved_revision(a.model,a.model_revision)
    if p.get("resolved_revision") and actual!=p["resolved_revision"]:raise ValueError("resolved target snapshot mismatch")
    net=make_prefix(**p["architecture"],teacher=teacher_rows(model,p["vocab"],device)).to(device)
    net.load_state_dict(p["weights"])
    return p,net.eval()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3.5-2B");p.add_argument("--model-revision")
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--seed",type=int,default=2701);p.add_argument("--horizon",type=int,choices=[16,32],default=32)
    p.add_argument("--teacher-tokens",type=int,default=131072);p.add_argument("--teacher-max-new",type=int,default=256)
    p.add_argument("--teacher-stride",type=int,default=1);p.add_argument("--teacher-topk",type=int,default=64)
    p.add_argument("--shortlist",type=int,default=32768);p.add_argument("--dim",type=int,default=384);p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=16);p.add_argument("--train-steps",type=int,default=3000);p.add_argument("--finetune-steps",type=int,default=1500)
    p.add_argument("--calibration-steps",type=int,default=500);p.add_argument("--validation-windows",type=int,default=3000)
    p.add_argument("--min-validation-examples",type=int,default=1500)
    p.add_argument("--temperature",type=float,default=2.);p.add_argument("--kd-weight",type=float,default=.35)
    p.add_argument("--hidden-weight",type=float,default=.7);p.add_argument("--survival-weight",type=float,default=.75)
    p.add_argument("--rank-weight",type=float,default=.25);p.add_argument("--rank-margin",type=float,default=.5)
    p.add_argument("--prefix-decay",type=float,default=.8);p.add_argument("--free-weight",type=float,default=.7)
    p.add_argument("--lr",type=float,default=.0006);p.add_argument("--max-train-repeat",type=float,default=.25)
    p.add_argument("--natural-jsonl");p.add_argument("--reference-checkpoint");p.add_argument("--allow-reference-dtype-transfer",action="store_true")
    p.add_argument("--checkpoint",required=True)
    return p


def main():
    p=parser();a=p.parse_args()
    if (min(a.teacher_tokens,a.teacher_stride,a.teacher_topk,a.shortlist,a.dim,a.layers,a.batch_size,a.train_steps,
            a.finetune_steps,a.calibration_steps,a.validation_windows,a.min_validation_examples)<1
        or a.teacher_max_new<=a.horizon or a.shortlist<2 or a.dim<8 or a.validation_windows<a.min_validation_examples
        or not 0<=a.max_train_repeat<=1 or not 0<a.prefix_decay<=1 or not 0<=a.kd_weight<=1 or not 0<=a.free_weight<=1
        or not all(math.isfinite(x) and x>=0 for x in (a.rank_weight,a.rank_margin,a.hidden_weight,a.survival_weight,a.lr,a.temperature))
        or a.lr<=0 or a.temperature<=0):p.error("invalid training configuration")
    if Path(a.checkpoint).exists():p.error("checkpoint already exists")
    for path in (a.natural_jsonl,a.reference_checkpoint):
        if path and not Path(path).is_file():p.error(f"not found: {path}")
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.qwen.qwen_v27_train import load as load_old
    device=torch.device("cuda",a.gpu);torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(a.seed)
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.model_revision)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.model_revision,dtype=getattr(torch,a.dtype)).to(device).eval()
    revision=getattr(model.config,"_commit_hash",None)
    from experiments.qwen.run_qwen_v272 import resolved_revision
    resolved=resolved_revision(a.model,a.model_revision)
    e=model.generation_config.eos_token_id;eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:eos.add(tok.eos_token_id)
    if not eos:raise ValueError("EOS-aware teacher requires EOS IDs")
    def encode(q,chat=True):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([dict(role="user",content=q)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return tok(q,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        return tok(q,return_tensors="pt").input_ids.to(device)
    started=time.monotonic();banks,vocab,vsize,meta=collect(model,tok,device,eos,a,encode)
    if len(banks["validation"])<a.min_validation_examples:raise ValueError("too few validation windows")
    arch=dict(hidden_size=banks["train"].hidden.shape[-1],vocab_size=len(vocab),horizon=a.horizon,
              dim=a.dim,layers=a.layers,prefix_decay=a.prefix_decay)
    teacher=teacher_rows(model,vocab,device)
    reference=reference_vocab=None;ref_training_dtype=None
    if a.reference_checkpoint:
        la=copy.copy(a);la.checkpoint=a.reference_checkpoint
        info=torch.load(la.checkpoint,map_location="cpu",weights_only=True)
        la.seed=info["training_config"]["seed"]
        if a.allow_reference_dtype_transfer:la.dtype=info["dtype"]
        del info
        ref,reference=load_old(model,device,la);reference_vocab=ref["vocab"];ref_training_dtype=ref["dtype"];del ref
    # Frozen target no longer needed during small-drafter training.
    model.to("cpu");del model;torch.cuda.empty_cache()
    net=make_prefix(**arch,teacher=teacher).to(device)
    fit(net,banks,a,device)
    bank=banks["validation"];indices=validation_indices(bank,a.validation_windows,a.seed)
    print(f"Validating improved predictor on {len(indices)} frozen windows",flush=True)
    results=evaluate(net,vocab,bank,indices,vsize,a,device)
    previous=evaluate(reference,reference_vocab,bank,indices,vsize,a,device) if reference is not None else None
    h,anchor,_=banks["calibration"].batch(slice(0,32),a.horizon,"cpu",False)
    payload=dict(schema=SCHEMA,model=a.model,dtype=a.dtype,requested_revision=a.model_revision,model_revision=revision,
        resolved_revision=resolved,architecture=arch,vocab=vocab,metrics=results["all"],validation=results,reference_validation=previous,
        reference_training_dtype=ref_training_dtype,training_config=vars(a).copy(),corpus=meta,
        weights={k:v.detach().cpu() for k,v in net.state_dict().items()},probe_h=h,probe_a=anchor,
        elapsed_seconds=time.monotonic()-started)
    save_checkpoint(a.checkpoint,payload)
    atomic_json(Path(a.checkpoint).with_suffix(".metrics.json"),{k:v for k,v in payload.items() if k not in ("weights","vocab","probe_h","probe_a")})
    print("V27.2 validation:",json.dumps(dict(improved=results,previous=previous)),flush=True)

if __name__=="__main__":main()
