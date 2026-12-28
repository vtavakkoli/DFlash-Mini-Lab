"""One shared teacher token bank, long-horizon curriculum and prefix survival.
Store hidden states per token, not per overlapping prediction window.
"""
import hashlib
import json
import math
import time
from pathlib import Path
from collections import Counter
from experiments.qwen.qwen_v26_causal import make_prefix,at_risk_mask
from experiments.qwen.qwen_v24_direct import coarse_kd
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.qwen_v26_corpus import splits,manifest,normalized
from experiments.qwen.run_qwen_v21 import save_checkpoint

SCHEMA="v27-long-prefix-1"
PILOT_TOPICS=("soap film interference","bimetallic strips","wooden dovetail joints","peat bog formation",
              "geodesic domes","tidal mill design","porcelain enamels","optical polarizers")
FINAL_TOPICS=("electrostatic precipitators","kelp forest ecology","aerial photogrammetry","tessellated pavements",
              "mechanical seismographs","lichen dye extraction","catenary arches","copper patination",
              "submarine canyons","holographic interferometry")
PILOT_TEMPLATES=("Explain {} with a concrete example.","Describe one practical use and one limitation of {}.")
FINAL_TEMPLATES=("Write a beginner-friendly explanation of {}.","Explain the principles underlying {}.",
    "Describe a practical example involving {}.","Compare two approaches to understanding {}.",
    "Write an educational article about {} with examples.")
def evaluation_cases(suite):
    if suite=="pilot":topics,templates=PILOT_TOPICS,PILOT_TEMPLATES
    elif suite=="confirmation":topics,templates=FINAL_TOPICS,FINAL_TEMPLATES
    else:raise ValueError(suite)
    return [(topic,t.format(topic),None) for topic in topics for t in templates]

def window_indices(lengths,horizon,stride):
    if horizon<1 or stride<1:raise ValueError("invalid window geometry")
    starts=[];off=0
    for length in lengths:
        starts.extend(off+i for i in range(0,max(0,length-horizon),stride))
        off+=length
    return starts

def curriculum(step,total,horizon):
    """First learn usable short prefixes; later train the full horizon."""
    if step<=max(1,total//5):return min(4,horizon)
    if step<=max(1,total*2//5):return min(8,horizon)
    if step<=max(1,total*3//5):return min(16,horizon)
    return horizon

class Bank:
    def __init__(self,records,horizon,stride):
        import torch
        lengths=[len(x["tokens"]) for x in records]
        self.refs=torch.tensor(window_indices(lengths,horizon,stride),dtype=torch.long)
        self.tokens=torch.cat([x["tokens"] for x in records])
        self.hidden=torch.cat([x["hidden"] for x in records])
        self.soft_ids=torch.cat([x["soft_ids"] for x in records])
        self.soft_probs=torch.cat([x["soft_probs"] for x in records])
        self.horizon=horizon;self.prompts=len(records)
        if not len(self.refs):raise ValueError("no aligned windows")
    def bind(self,vocab,vocab_size):
        import torch
        self.oov=len(vocab)
        mapping=torch.full((vocab_size,),self.oov,dtype=torch.long)
        mapping[torch.tensor(vocab,dtype=torch.long)]=torch.arange(self.oov)
        self.mapped=mapping[self.tokens.long()]
        mapped=mapping[self.soft_ids.long()]
        self.mapped_soft=torch.where(mapped==self.oov,-1,mapped).to(torch.int32)
        del self.soft_ids
    def __len__(self):return len(self.refs)
    def batch(self,indices,steps,device,distill=True):
        import torch
        i=self.refs[indices]
        j=i[:,None]+torch.arange(1,steps+1)
        fields=[self.hidden[i].float(),self.mapped[i],self.mapped[j]]
        if distill:fields.extend((self.mapped_soft[j].long(),self.soft_probs[j].float(),self.hidden[j].float()))
        return tuple(v.to(device) for v in fields)

def collect(model,tok,device,eos,a,encode):
    import torch
    corpus=splits(a.seed,a.corpus_file)
    from experiments.qwen.qwen_v27_verify import CALIBRATION
    blocked=set(normalized(q) for _,q,_ in evaluation_cases("pilot")+evaluation_cases("confirmation"))
    blocked.update(normalized(x) for x in CALIBRATION)
    # Exact/substring filtering of our evaluation prompts; no semantic guarantee.
    for name in corpus:
        corpus[name]=[(q,chat) for q,chat in corpus[name] if not any(x in normalized(q) for x in blocked)]
    quotas=dict(train=int(.7*a.teacher_tokens),calibration=int(.15*a.teacher_tokens))
    quotas["validation"]=a.teacher_tokens-sum(quotas.values());banks={};start=time.monotonic()
    for name,prompts in corpus.items():
        total=0;records=[];next_report=512
        for q,chat in prompts:
            if total>=quotas[name]:break
            ids=encode(q,chat);tokens=[];hidden=[];si=[];sp=[]
            count=min(a.teacher_max_new,quotas[name]-total)
            with torch.inference_mode():
                # No experimental single-token kernel or logits_to_keep.
                state=model(input_ids=ids,use_cache=True,output_hidden_states=True)
                for _ in range(count):
                    logits=state.logits[0,-1].float()
                    top=logits.topk(min(a.teacher_topk,logits.numel()))
                    nxt=int(logits.argmax())
                    hidden.append(state.hidden_states[-1][0,-1].to("cpu",dtype=torch.float16))
                    si.append(top.indices.to("cpu",dtype=torch.int32))
                    sp.append((top.values/a.temperature-(logits/a.temperature).logsumexp(0)).exp().to("cpu",dtype=torch.float16))
                    tokens.append(nxt);total+=1
                    if total>=next_report or total==quotas[name]:
                        dt=time.monotonic()-start
                        print(f"Teacher {name} {total}/{quotas[name]} tokens elapsed={dt:.0f}s",flush=True);next_report=total+512
                    if nxt in eos or len(tokens)==count:break
                    state=model(input_ids=torch.tensor([[nxt]],device=device),past_key_values=state.past_key_values,
                        use_cache=True,output_hidden_states=True)
            records.append(dict(tokens=torch.tensor(tokens,dtype=torch.int32),hidden=torch.stack(hidden),
                soft_ids=torch.stack(si),soft_probs=torch.stack(sp)))
        if total!=quotas[name]:raise RuntimeError(f"teacher {name} collected {total}/{quotas[name]}")
        banks[name]=Bank(records,a.horizon,a.teacher_stride)
        print(f"Teacher {name} complete: {total} tokens, {len(banks[name])} windows",flush=True)
    vocab_size=model.get_output_embeddings().weight.shape[0]
    vocab=[x for x,_ in Counter(banks["train"].tokens.tolist()).most_common(a.shortlist)]
    for bank in banks.values():bank.bind(vocab,vocab_size)
    meta=manifest(a.seed,a.corpus_file)
    meta["v27_filtered_split_sha256"]=hashlib.sha256(json.dumps(corpus,sort_keys=True).encode()).hexdigest()
    meta["v27_pilot_sha256"]=hashlib.sha256(json.dumps(evaluation_cases("pilot")).encode()).hexdigest()
    meta["v27_confirmation_sha256"]=hashlib.sha256(json.dumps(evaluation_cases("confirmation")).encode()).hexdigest()
    return banks,vocab,meta

def expected_prefix_loss(net,h,anchor,y,si,sp,fh,a,free_weight):
    """Optimize differentiable E[prefix length], plus reachable on-policy
    prefix CE/KD and hidden distillation. Future OOVs cannot count as success."""
    import torch
    import torch.nn.functional as F
    k=y.shape[1]
    forced,ff,_=net.rollout(h,anchor,y,1.,steps=k)
    free,xf,pred=net.rollout(h,anchor,steps=k)
    risk,prefix,_=at_risk_mask(pred,y,net.oov)
    def terms(logits,x,mask):
        ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
        kd=coarse_kd(logits,si,sp,a.temperature)
        hh=1-F.cosine_similarity(net.hidden_head(x).float(),fh.float(),dim=-1)
        weight=net.prefix_weights[:k]*mask.float()
        return sum((v*weight).sum()/weight.sum().clamp_min(1.)*c for v,c in
            ((ce,1-a.kd_weight),(kd,a.kd_weight*a.temperature**2),(hh,a.hidden_weight)))
    p=forced.float().log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1).exp()
    soft=(p*(y!=net.oov)).cumprod(-1).sum(-1).mean()
    total=(1-free_weight)*terms(forced,ff,torch.ones_like(risk))+free_weight*terms(free,xf,risk)
    # Unnormalized expected length keeps the early-prefix gradient relevant
    # at horizon 32, instead of dividing its signal by 32.
    total=total-a.survival_weight*soft
    return total,dict(soft_prefix=float(soft.detach()),actual_prefix=float(prefix.sum(-1).float().mean()),
                      active_horizon=k,at_risk=float(risk.float().mean()))

def fit(net,banks,a,device):
    import torch
    rng=torch.Generator().manual_seed(a.seed+17)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    total=a.train_steps+a.finetune_steps;start=time.monotonic();net.train()
    for step in range(1,total+1):
        k=curriculum(step,a.train_steps,a.horizon) if step<=a.train_steps else a.horizon
        idx=torch.randint(len(banks["train"]),(a.batch_size,),generator=rng)
        batch=banks["train"].batch(idx,k,device)
        loss,m=expected_prefix_loss(net,*batch,a,a.free_weight if step>a.train_steps else a.free_weight*.5)
        if not torch.isfinite(loss):raise RuntimeError("nonfinite V27 loss")
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step==1 or step%50==0 or step==total:
            print(f"Train {step}/{total} loss={float(loss.detach()):.4f} {m} ETA={(time.monotonic()-start)*(total-step)/step:.0f}s",flush=True)
    net.eval()
    opt=torch.optim.AdamW([*net.accept.parameters(),*net.gate.parameters(),*net.gate_anchor.parameters()],lr=a.lr)
    bank=banks["calibration"];start=time.monotonic()
    for step in range(1,a.calibration_steps+1):
        idx=torch.randint(len(bank),(a.batch_size,),generator=rng);h,anchor,y=bank.batch(idx,a.horizon,device,False)
        with torch.no_grad():
            p,f,u=net.propose_batch(h,anchor);risk,_,same=at_risk_mask(p,y,net.oov)
        loss=0.
        for logit in (net.hazards(f,u),net.gate_logits(h,anchor)):
            terms=torch.nn.functional.binary_cross_entropy_with_logits(logit,same.float(),reduction="none")
            loss=loss+(terms*risk).sum()/risk.sum().clamp_min(1.)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step==1 or step%50==0 or step==a.calibration_steps:
            print(f"Calibrate {step}/{a.calibration_steps} loss={float(loss.detach()):.4f} ETA={(time.monotonic()-start)*(a.calibration_steps-step)/step:.0f}s",flush=True)

def validate(net,bank,a,device):
    import torch
    n=0;match=0;covered=0;prefix_counts=torch.zeros(a.horizon);brier=0.;gate_brier=0.
    with torch.inference_mode():
        for i in range(0,len(bank),a.batch_size):
            h,anchor,y=bank.batch(slice(i,i+a.batch_size),a.horizon,device,False)
            p,f,u=net.propose_batch(h,anchor);_,prefix,same=at_risk_mask(p,y,net.oov)
            prob=net.survival(f,u);gate=net.gate_survival(h,anchor)
            n+=len(y);match+=int(same.sum());covered+=int((y!=net.oov).sum());prefix_counts+=prefix.sum(0).cpu()
            brier+=float((prob-prefix.float()).square().sum());gate_brier+=float((gate-prefix.float()).square().sum())
    return dict(examples=n,token_agreement=match/(n*a.horizon),shortlist_coverage=covered/(n*a.horizon),
        mean_accepted_prefix=float(prefix_counts.sum()/n),mean_prefix_16=float(prefix_counts[:16].sum()/n),
        survival_empirical=(prefix_counts/n).tolist(),survival_brier=brier/(n*a.horizon),gate_brier=gate_brier/(n*a.horizon))

def train(model,tok,device,eos,a,encode):
    import torch
    path=Path(a.checkpoint)
    if path.exists():raise FileExistsError(path)
    start=time.monotonic();banks,vocab,corpus_meta=collect(model,tok,device,eos,a,encode)
    if len(banks["validation"])<a.min_validation_examples:raise ValueError("too few held-out windows")
    arch=dict(hidden_size=banks["train"].hidden.shape[-1],vocab_size=len(vocab),horizon=a.horizon,
              dim=a.dim,layers=a.layers,prefix_decay=a.prefix_decay)
    torch.manual_seed(a.seed);net=make_prefix(**arch).to(device)
    fit(net,banks,a,device);m=validate(net,banks["validation"],a,device)
    h,anchor,_=banks["calibration"].batch(slice(0,32),a.horizon,"cpu",False)
    payload=dict(schema=SCHEMA,model=a.model,dtype=a.dtype,requested_revision=a.model_revision,
        model_revision=getattr(model.config,"_commit_hash",None),architecture=arch,vocab=vocab,
        metrics=m,training_config=vars(a).copy(),corpus=corpus_meta,
        splits={k:dict(tokens=len(v.tokens),prompts=v.prompts,windows=len(v)) for k,v in banks.items()},
        weights={k:v.detach().cpu() for k,v in net.state_dict().items()},probe_h=h,probe_a=anchor,
        elapsed_seconds=time.monotonic()-start)
    save_checkpoint(path,payload)
    atomic_json(path.with_suffix(".metrics.json"),{k:v for k,v in payload.items() if k not in ("weights","vocab","probe_h","probe_a")})
    print("V27 held-out:",json.dumps(m),flush=True)

def load(model,device,a):
    import torch
    p=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if (p["schema"]!=SCHEMA or p["model"]!=a.model or p["dtype"]!=a.dtype
        or p["requested_revision"]!=a.model_revision or p["model_revision"]!=getattr(model.config,"_commit_hash",None)
        or p["architecture"]["horizon"]!=a.horizon or p["training_config"]["seed"]!=a.seed):
        raise ValueError("V27 checkpoint target/revision/dtype/horizon/seed mismatch")
    net=make_prefix(**p["architecture"]).to(device);net.load_state_dict(p["weights"])
    return p,net.eval()
