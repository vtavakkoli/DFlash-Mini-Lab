"""V21: variational masked-block diffusion drafter with risk-gated verification.

Train on separate teacher prompt groups, fit prefix-acceptance hazards on
out-of-training drafts, and measure on held-out teacher contexts + matched
greedy/V20 benchmark suites. No target weight updates. Latent sampling never
changes the independent greedy verifier. One-pass absorbing-mask denoising
is a lightweight diffusion-style prototype, not an official DFlash checkpoint.
"""
import argparse
import json
import random
import time
from pathlib import Path

from experiments.qwen.qwen_v21_latent import (LatentProducer, aligned_windows, make_model, prompt_splits,
                             shortlist)
from experiments.qwen.run_qwen_v19 import GateConfig, decode_v19, first_mismatch
from experiments.qwen.run_qwen_v20 import (Config, Snapshotter, decode_tokens, decode_v20,
                          make_snapshotter, summarize as summarize_v20)


def collect(model,tok,device,budget,horizon,max_new,stride,seed,eos):
    """Produce cached-greedy contexts using independent prompts, split by prompt."""
    import torch

    splits=prompt_splits(seed)
    quotas={"train":int(.70*budget),"calibration":int(.15*budget)}
    quotas["validation"]=budget-sum(quotas.values())
    result={}
    started=time.monotonic()
    for name,prompts in splits.items():
        features=[]; anchors=[]; futures=[]; total=0; used=0
        for question,chat in prompts:
            if total>=quotas[name]:
                break
            if chat and tok.chat_template:
                question=tok.apply_chat_template([{"role":"user","content":question}],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tok(question,return_tensors="pt",add_special_tokens=not chat).input_ids.to(device)
            generated=[]; contexts=[]
            count=min(max_new,quotas[name]-total)
            with torch.inference_mode():
                state=model(input_ids=ids,use_cache=True,output_hidden_states=True)
                for _ in range(count):
                    nxt=int(state.logits[0,-1].argmax())
                    # Copy to ordinary CPU memory; inference tensors cannot
                    # be saved for backward directly by trainable layers.
                    contexts.append(state.hidden_states[-1][0,-1].to(device="cpu",dtype=torch.float32))
                    generated.append(nxt)
                    if nxt in eos or len(generated)==count:
                        break
                    state=model(input_ids=torch.tensor([[nxt]],device=device),
                                past_key_values=state.past_key_values,use_cache=True,
                                output_hidden_states=True)
            for i,anchor,future in aligned_windows(generated,horizon,stride):
                features.append(contexts[i])
                anchors.append(anchor)
                futures.append(future)
            total+=len(generated); used+=1
            if used%5==0 or total>=quotas[name]:
                elapsed=time.monotonic()-started
                print(f"Teacher {name} {total}/{quotas[name]} tokens examples={len(features)} elapsed={elapsed:.0f}s",flush=True)
        if not features or total<quotas[name]:
            raise RuntimeError(f"Teacher split {name}: collected {total}/{quotas[name]} tokens and {len(features)} full windows; lower token quota or raise teacher-max-new")
        result[name]=dict(h=torch.stack(features).float(),anchors=anchors,futures=futures,
                          tokens=total,prompts=used)
    return result


def map_data(data,vocab):
    import torch
    mapping={token:i for i,token in enumerate(vocab)}
    oov=len(vocab)
    return {name:dict(h=d["h"],a=torch.tensor([mapping.get(t,oov) for t in d["anchors"]]),
                     y=torch.tensor([[mapping.get(t,oov) for t in row] for row in d["futures"]]),
                     tokens=d["tokens"],prompts=d["prompts"]) for name,d in data.items()}


def batch(data,batch_size,device,generator):
    import torch
    i=torch.randint(len(data["a"]),(batch_size,),generator=generator)
    return tuple(data[k][i].to(device) for k in ("h","a","y"))


def fit_drafter(net,data,a,device,seed,label):
    import torch
    gen=torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.lr)
    net.train()
    started=time.monotonic()
    for step in range(1,a.train_steps+1):
        h,anchor,y=batch(data["train"],a.batch_size,device,gen)
        optimizer.zero_grad(set_to_none=True)
        # Warm the KL coefficient to reduce prior/posterior collapse risk.
        beta=a.beta*min(1.,step/max(1,a.train_steps//4))
        loss,parts=net.train_loss(h,anchor,y,beta,a.prior_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{label} nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if step==1 or step%50==0 or step==a.train_steps:
            elapsed=time.monotonic()-started
            d,p,k=(float(x) for x in parts)
            print(f"{label} Train {step}/{a.train_steps} denoise={d:.3f} prior={p:.3f} KL={k:.3f} ETA={elapsed*(a.train_steps-step)/step:.0f}s",flush=True)

    # Fit the acceptance hazard on out-of-training prior drafts, not the
    # teacher-forced decoder and not the final validation/benchmark prompts.
    net.eval()
    opt=torch.optim.AdamW(net.accept.parameters(),lr=a.lr)
    started=time.monotonic()
    for step in range(1,a.calibration_steps+1):
        h,anchor,y=batch(data["calibration"],a.batch_size,device,gen)
        with torch.no_grad():
            candidate,features,aux=net.propose_batch(h,anchor,sample=(step%3==0 and not net.deterministic),steps=a.denoise_steps)
            same=(candidate==y)&(candidate!=net.oov)&(y!=net.oov)
            prefix=same.long().cumprod(-1).bool()
            # The first mismatch is observed; following conditional hazards
            # are censored (not negative independent token labels).
            at_risk=torch.cat((torch.ones_like(prefix[:,:1]),prefix[:,:-1]),dim=-1)
        logits=net.hazards(features,aux)
        raw=torch.nn.functional.binary_cross_entropy_with_logits(logits,same.float(),reduction="none")
        loss=(raw*at_risk).sum()/at_risk.sum().clamp_min(1)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{label} nonfinite calibration loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step==1 or step%50==0 or step==a.calibration_steps:
            elapsed=time.monotonic()-started
            print(f"{label} Calibrate {step}/{a.calibration_steps} loss={float(loss.detach()):.4f} ETA={elapsed*(a.calibration_steps-step)/step:.0f}s",flush=True)
    return validate(net,data["validation"],a.batch_size,device,a.denoise_steps)


def validate(net,data,batch_size,device,denoise_steps=1):
    import torch
    net.eval()
    n=matches=accepted=covered=0
    brier=0.
    by_position=None
    with torch.inference_mode():
        for i in range(0,len(data["a"]),batch_size):
            h,anchor,y=(data[k][i:i+batch_size].to(device) for k in ("h","a","y"))
            candidate,features,aux=net.propose_batch(h,anchor,steps=denoise_steps)
            same=(candidate==y)&(candidate!=net.oov)&(y!=net.oov)
            prefix=same.long().cumprod(-1)
            survival=net.survival(features,aux)
            n+=len(y)
            matches+=int(same.sum())
            accepted+=int(prefix.sum())
            covered+=int((y!=net.oov).sum())
            brier+=float((survival-prefix.float()).square().sum())
            counts=prefix.sum(0).cpu()
            by_position=counts if by_position is None else by_position+counts
    horizon=net.horizon
    return dict(examples=n,token_agreement=matches/(n*horizon),
                mean_accepted_prefix=accepted/n,acceptance=accepted/(n*horizon),
                shortlist_coverage=covered/(n*horizon),
                survival_brier=brier/(n*horizon),survival_empirical=(by_position/n).tolist())


def save_checkpoint(path,payload):
    import torch
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)


def load_or_train(model,tok,device,eos,a):
    import torch
    path=Path(a.checkpoint)
    revision=getattr(model.config,"_commit_hash",None)
    if a.reuse_checkpoint:
        if not path.is_file():
            raise FileNotFoundError(path)
        # We only need tensor state dictionaries and primitive metadata.
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
        if (ckpt["schema"]!=1 or ckpt["model"]!=a.model
                or ckpt["model_revision"]!=revision or ckpt["dtype"]!=a.dtype
                or ckpt.get("denoise_steps",1)!=a.denoise_steps):
            raise ValueError("Checkpoint model/revision/precision/denoising mismatch; retrain")
        nets={}
        for name,weights in ckpt["weights"].items():
            net=make_model(**ckpt["architecture"],deterministic=name=="deterministic").to(device)
            net.load_state_dict(weights)
            nets[name]=net.eval()
        print(f"Loaded {path}; held-out metrics: {json.dumps(ckpt['validation'])}",flush=True)
        return nets,ckpt["vocab"],ckpt["validation"],ckpt["architecture"],ckpt["preparation_seconds"]
    if path.exists() and not a.overwrite_checkpoint:
        raise FileExistsError(f"{path} exists; use --reuse-checkpoint or --overwrite-checkpoint")
    started=time.monotonic()
    raw=collect(model,tok,device,a.teacher_tokens,a.block,a.teacher_max_new,a.teacher_stride,
                a.seed,eos)
    vocab=shortlist(raw["train"]["futures"],raw["train"]["anchors"],a.shortlist)
    data=map_data(raw,vocab)
    del raw
    architecture=dict(hidden_size=data["train"]["h"].shape[-1],vocab_size=len(vocab),
                      horizon=a.block,dim=a.dim,zdim=a.zdim,layers=a.layers)
    nets={}; weights={}; validation={}
    for i,name in enumerate(["latent"]+(["deterministic"] if a.train_deterministic else [])):
        torch.manual_seed(a.seed)
        net=make_model(**architecture,deterministic=name=="deterministic").to(device)
        validation[name]=fit_drafter(net,data,a,device,a.seed,name)
        print(f"{name} held-out: {json.dumps(validation[name])}",flush=True)
        nets[name]=net
        weights[name]={k:v.detach().cpu() for k,v in net.state_dict().items()}
    elapsed=time.monotonic()-started
    save_checkpoint(path,dict(schema=1,model=a.model,model_revision=revision,dtype=a.dtype,
        architecture=architecture,vocab=vocab,weights=weights,validation=validation,
        denoise_steps=a.denoise_steps,preparation_seconds=elapsed,training_config=vars(a),
        splits={name:dict(tokens=d["tokens"],prompts=d["prompts"],examples=len(d["a"])) for name,d in data.items()}))
    print(f"Checkpoint saved: {path} (preparation {elapsed:.0f}s)",flush=True)
    return nets,vocab,validation,architecture,elapsed


def decode_v21(model,ids,limit,eos,drafter,config,snapshotter,net,vocab,a,seed):
    import torch
    device=ids.device
    token_map={t:i for i,t in enumerate(vocab)}
    oov=len(vocab)
    hidden=None
    # Separate generator stream for optional latent samples across requests.
    # Default prior mean is deterministic. use fork_rng to restore RNG state.
    def forward(tokens,cache,verify):
        nonlocal hidden
        state=model(input_ids=torch.tensor([tokens],device=device),
                    past_key_values=cache,use_cache=True,output_hidden_states=True)
        hidden=state.hidden_states[-1][0,-1].detach().float().unsqueeze(0)
        predicted=(state.logits[0].argmax(-1).tolist() if verify
                   else [int(state.logits[0,-1].argmax())])
        return state.past_key_values,predicted

    def predict(nxt):
        n=a.latent_samples if not net.deterministic else 1
        anchor=torch.full((n,),token_map.get(nxt,oov),device=device,dtype=torch.long)
        # One batched denoising pass across latent trajectories; row 0 is
        # the prior mean, additional rows are draws from the learned prior.
        idx,features,aux=net.propose_batch(hidden.expand(n,-1),anchor,
                                           sample=n>1,mean_first=True,steps=a.denoise_steps)
        survival=net.survival(features,aux).tolist()
        return [([vocab[j] if j<oov else None for j in row],probs)
                for row,probs in zip(idx.tolist(),survival)]

    producer=LatentProducer(predict,net.horizon,time.perf_counter,a.query_interval,
                            a.latent_min_gain,a.latent_explore,a.risk_weight)
    with torch.inference_mode(),torch.random.fork_rng(devices=[device.index]):
        # Seed only the selected CUDA device; no other allocated GPU is used.
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
        torch.cuda.synchronize(device)
        started=time.perf_counter()
        output,metrics=decode_tokens(ids[0].tolist(),limit,eos,drafter,config,forward,
                                     snapshotter.clone,neural=producer)
        torch.cuda.synchronize(device)
        metrics["seconds"]=time.perf_counter()-started
    return output,metrics


def summarize(rows,methods,expected,suite):
    summary=summarize_v20(rows,methods,expected,suite)
    for name in methods:
        if "latent" not in rows[0][name]["sources"]:
            continue
        group=[r[name] for r in rows]
        m=summary[name]
        latent=[r["sources"]["latent"] for r in group]
        m["sources"]["latent"]={k:(max(x[k] for x in latent) if k=="max_draft" else sum(x[k] for x in latent)) for k in latent[0]}
        m.update({k:sum(x[k] for x in group) for k in ("greedy_steps","cooldown_steps","no_candidate_steps","budget_steps")})
        m["budget"]={k:(max(x["budget"][k] for x in group) if k=="max_debt"
                       else min(x["budget"][k] for x in group) if k=="min_balance"
                       else sum(x["budget"][k] for x in group)) for k in group[0]["budget"]}
        m["latent_accepted"]=m["sources"]["latent"]["accepted"]
        m["latent_proposed"]=m["sources"]["latent"]["proposed"]
        m["latent_acceptance"]=m["latent_accepted"]/max(1,m["latent_proposed"])
        m["eligible_for_latent_speedup_claim"]=m["eligible_for_speedup_claim"] and m["latent_accepted"]>0
        if "v20" in summary:
            m["speedup_vs_v20"]=m["speedup"]/summary["v20"]["speedup"]
            m["eligible_for_latent_speedup_claim"] &= m["speedup_vs_v20"]>1
        else:
            m["eligible_for_latent_speedup_claim"]=False
    return summary


def main(experiment=None):
    primary="v21" if experiment is None else experiment.primary
    p=argparse.ArgumentParser(description=__doc__ if experiment is None else experiment.description)
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--suite",choices=["legacy","legacy-eos","fast","generation","long"],default="fast")
    p.add_argument("--tokens",type=int,default=256)
    p.add_argument("--train-tokens",type=int,default=1024,help="V15 n-gram teacher tokens per prompt, matched V20")
    p.add_argument("--teacher-tokens",type=int,default=16384)
    p.add_argument("--teacher-max-new",type=int,default=192)
    p.add_argument("--teacher-stride",type=int,default=2)
    p.add_argument("--block",type=int,default=8)
    p.add_argument("--dim",type=int,default=128)
    p.add_argument("--zdim",type=int,default=32)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--denoise-steps",type=int,choices=[1,2],default=1)
    p.add_argument("--shortlist",type=int,default=8192)
    p.add_argument("--train-steps",type=int,default=400)
    p.add_argument("--calibration-steps",type=int,default=120)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--beta",type=float,default=.01)
    p.add_argument("--prior-weight",type=float,default=1.)
    p.add_argument("--seed",type=int,default=2021)
    p.add_argument("--latent-samples",type=int,default=2)
    p.add_argument("--risk-weight",type=float,default=.10)
    p.add_argument("--query-interval",type=int,default=8)
    p.add_argument("--latent-min-gain",type=float,default=1.05)
    p.add_argument("--latent-explore",type=int,default=1)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--source",choices=["combined","local","ngram","latent"],default="combined",
                   help="V21 source ablation; latent disables retrieval")
    p.add_argument("--snapshot-mode",choices=["auto","full"],default="auto")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--compare-v19",action="store_true")
    p.add_argument("--skip-v20",action="store_true")
    p.add_argument("--train-deterministic",action="store_true")
    p.add_argument("--compare-deterministic",action="store_true")
    p.add_argument("--train-only",action="store_true")
    p.add_argument("--reuse-checkpoint",action="store_true")
    p.add_argument("--overwrite-checkpoint",action="store_true")
    p.add_argument("--checkpoint",default=f"logs/{primary}-latent.pt")
    p.add_argument("--output",default=f"logs/{primary}.json")
    if experiment is not None:
        experiment.add_args(p)
    a=p.parse_args()
    if experiment is not None:
        experiment.validate_args(p,a)
    if (min(a.tokens,a.train_tokens,a.teacher_tokens,a.teacher_max_new,a.teacher_stride,
            a.block,a.dim,a.zdim,a.layers,a.shortlist,a.train_steps,a.calibration_steps,
            a.batch_size,a.latent_samples,a.query_interval,a.width,a.limit,a.repeats)<1
            or a.gpu<0 or a.seed<0 or a.latent_explore<0 or a.block<3
            or a.teacher_max_new<=a.block or a.teacher_tokens<max(100,20*a.block)
            or a.shortlist<2 or a.dim%4 or a.lr<=0 or a.beta<0 or a.prior_weight<=0
            or a.latent_min_gain<1 or a.risk_weight<0):
        p.error("invalid V21 lengths, dimensions, or training options")
    if a.compare_deterministic and not (a.train_deterministic or a.reuse_checkpoint):
        p.error("--compare-deterministic requires --train-deterministic or a matching checkpoint")

    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from experiments.qwen.run_qwen_v15 import Drafter,PROMPTS,TRAIN,run as v15_run
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v17 import suite as v17_suite
    from experiments.qwen.run_qwen_v18 import decode as v18_decode

    device=torch.device("cuda",a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"[GPU {a.gpu}] Loading {a.model} ({a.dtype})",flush=True)
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id
    eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    # Teacher preparation always honors EOS independently of evaluation suite.
    prepare=load_or_train if experiment is None else experiment.load_or_train
    nets,vocab,validation,architecture,preparation=prepare(model,tok,device,eos,a)
    if a.train_only:
        print("Training and held-out validation complete.",flush=True)
        return
    if a.compare_deterministic and "deterministic" not in nets:
        p.error("checkpoint does not contain independently trained deterministic ablation")
    if architecture["horizon"]<3:
        p.error("checkpoint horizon too short")
    if a.suite=="legacy":
        eos=set()

    def encode(q,chat=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([{"role":"user","content":q+(" Answer with only the answer, no explanation." if a.suite=="fast" else "")}],
                                      tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok(q,return_tensors="pt",add_special_tokens=not chat).input_ids.to(device)

    legacy_suite=a.suite in ("legacy","legacy-eos")
    tasks=([("legacy",q,None) for q in PROMPTS] if legacy_suite else
           cases() if a.suite=="fast" else v17_suite(a.suite))[:a.limit]
    t=time.monotonic()
    snapshotter=make_snapshotter(model,encode(tasks[0][1],not legacy_suite),a.snapshot_mode)
    metadata=dict(torch_version=torch.__version__,transformers_version=transformers.__version__,
                  gpu_name=torch.cuda.get_device_name(device),cuda_version=torch.version.cuda,
                  eos_ids=sorted(eos),model_revision=getattr(model.config,"_commit_hash",None),
                  snapshot_enabled=snapshotter.enabled,snapshot_reason=snapshotter.reason,
                  snapshot_preflight_seconds=time.monotonic()-t,latent_preparation_seconds=preparation,
                  checkpoint=str(a.checkpoint),architecture=architecture,denoise_steps=a.denoise_steps,heldout=validation)
    print(f"Snapshot: {snapshotter.reason}",flush=True)
    drafter=Drafter()
    t=time.monotonic()
    for i,q in enumerate(TRAIN,1):
        ids=encode(q)
        y,_=v15_run(model,ids,a.train_tokens)
        drafter.observe(ids[0].tolist()+y)
        elapsed=time.monotonic()-t
        print(f"Ngram training {i}/{len(TRAIN)} ETA={elapsed*(len(TRAIN)-i)/i:.0f}s",flush=True)
    metadata["ngram_training_seconds"]=time.monotonic()-t
    baseline_config=Config(width=a.width)
    config=Config(width=a.width,source="combined" if a.source=="latent" else a.source)
    v19_config=GateConfig(width=a.width)
    methods=(["v19"] if a.compare_v19 else [])+([] if a.skip_v20 else ["v20"])+[primary]
    if a.compare_deterministic:
        methods.append(primary+"_deterministic")
    if experiment is not None:
        methods.extend(experiment.controls(a,nets,p))
    rows=[]; expected=len(tasks)*a.repeats; started=time.monotonic()

    def run(name,ids,count,seed):
        if name=="v19":
            return decode_v19(model,ids,count,eos,drafter,v19_config)
        if name=="v20":
            return decode_v20(model,ids,count,eos,drafter,baseline_config,snapshotter)
        if name!= "baseline":
            key=("deterministic" if name.endswith("deterministic") else "latent")
            if experiment is not None:
                key=experiment.network_key(name)
            net=nets[key]
            return decode_v21(model,ids,count,eos,None if a.source=="latent" else drafter,
                              config,snapshotter,net,vocab,a,seed)
        return v18_decode(model,ids,count,eos,None,a.width,"baseline")

    def save():
        summary=summarize(rows,methods,expected,a.suite)
        if experiment is not None:
            experiment.add_summary(summary)
            if hasattr(experiment,"runtime_metadata"):
                metadata["runtime_drafter"]=experiment.runtime_metadata(nets)
        path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps(dict(config=vars(a),environment=metadata,summary=summary,rows=rows),indent=2))
        tmp.replace(path)
        return summary

    for i,(category,q,answer) in enumerate(tasks):
        ids=encode(q,not legacy_suite)
        for rep in range(a.repeats):
            order=["baseline"]+methods
            shift=(i+rep)%len(order)
            order=order[shift:]+order[:shift]
            seed=a.seed+i*a.repeats+rep
            if i==0 and rep==0:
                for name in order:
                    run(name,ids,min(8,a.tokens),seed)
            row=dict(question=q,category=category,answer=answer,repeat=rep,order=order)
            for name in order:
                y,m=run(name,ids,a.tokens,seed)
                row[name]=m
                row[name+"_ids"]=y
                row[name+"_text"]=tok.decode(y,skip_special_tokens=True)
                row[name+"_correct"]=correct(row[name+"_text"],answer) if answer is not None else None
            for name in methods:
                mismatch=first_mismatch(row["baseline_ids"],row[name+"_ids"])
                row[name+"_exact"]=mismatch is None
                row[name+"_mismatch"]=mismatch
                if mismatch:
                    print(f"EXACTNESS FAILURE {name} case={i+1} repeat={rep+1} {mismatch}",flush=True)
            rows.append(row)
            summary=save()
            n=len(rows)
            scores=" ".join(f"{name}={summary[name]['speedup']:.3f}x exact={row[name+'_exact']}" for name in methods)
            v=summary[primary]
            print(f"[GPU {a.gpu}] {a.suite} {n}/{expected} ({n/expected:.1%}) {scores} "
                  f"latent accepted={v['latent_accepted']}/{v['latent_proposed']} ETA={(time.monotonic()-started)*(expected-n)/n:.0f}s",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if any(not s["all_exact"] or s["regressions"] for s in summary.values()):
        raise SystemExit(2)


if __name__=="__main__":
    main()
