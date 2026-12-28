"""V22: classical cellular neural network (CeNN) variational block drafter.

A bounded, shared local feedback stencil replaces V21's global self-attention
denoiser. The conditional latent prior, teacher splits, masked training,
acceptance calibration and exact target verifier are otherwise unchanged.
Train independently matched zero-latent CeNN and V21 Transformer controls.
"""
import json
import statistics
import time
from pathlib import Path

from experiments.qwen.qwen_v21_latent import make_model, shortlist
from experiments.qwen.qwen_v22_cenn import make_cenn_model, validate_cenn, contraction_bound
from experiments.qwen.run_qwen_v21 import collect, map_data, fit_drafter, save_checkpoint, main as shared_main


def cenn_settings(a):
    return {k:getattr(a,k) for k in ("cenn_groups","cenn_steps","cenn_dt","cenn_rho")}


def model_for(name,architecture,cenn):
    if name=="transformer":
        return make_model(**architecture)
    if name not in ("latent","deterministic"):
        raise ValueError(f"Unknown V22 checkpoint network: {name}")
    return make_cenn_model(**architecture,**cenn,deterministic=name=="deterministic")


def measure_proposal(net,data,a,device):
    """Host-visible batch-of-trajectories latency; no target calls included."""
    import torch
    count=1 if net.deterministic else a.latent_samples
    h=data["h"][:1].to(device).expand(count,-1)
    anchor=data["a"][:1].to(device).expand(count)
    # Isolate random draws and measure the same device-to-host operations
    # needed by the actual V20/V21 controller.
    def query():
        ids,f,aux=net.propose_batch(h,anchor,sample=count>1,mean_first=True,
                                    steps=a.denoise_steps)
        return ids.tolist(),net.survival(f,aux).tolist()
    with torch.inference_mode(),torch.random.fork_rng(devices=[device.index]):
        with torch.cuda.device(device):
            torch.cuda.manual_seed(a.seed)
        for _ in range(5):
            query()
        torch.cuda.synchronize(device)
        times=[]
        for _ in range(30):
            t=time.perf_counter()
            query()
            torch.cuda.synchronize(device)
            times.append(1000*(time.perf_counter()-t))
    return dict(batch_trajectories=count,median_ms=statistics.median(times),
                mean_ms=statistics.mean(times),repeats=len(times))


class Experiment:
    primary="v22"
    description=__doc__

    @staticmethod
    def add_args(p):
        p.add_argument("--cenn-groups",type=int,default=8)
        p.add_argument("--cenn-steps",type=int,default=3)
        p.add_argument("--cenn-dt",type=float,default=.8)
        p.add_argument("--cenn-rho",type=float,default=.9)
        p.add_argument("--train-transformer-control",action="store_true",
                       help="Independently train the matched variational V21 denoiser on the same teacher data")
        p.add_argument("--compare-transformer-control",action="store_true")

    @staticmethod
    def validate_args(p,a):
        try:
            validate_cenn(a.dim,a.cenn_groups,a.cenn_steps,a.cenn_dt,a.cenn_rho)
        except ValueError as exc:
            p.error(str(exc))
        if a.compare_transformer_control and not (a.train_transformer_control or a.reuse_checkpoint):
            p.error("--compare-transformer-control needs a trained or reused Transformer control")

    @staticmethod
    def controls(a,nets,p):
        if not a.compare_transformer_control:
            return []
        if "transformer" not in nets:
            p.error("V22 checkpoint does not contain a matched Transformer control")
        return ["v21"]

    @staticmethod
    def network_key(name):
        return {"v22":"latent","v22_deterministic":"deterministic","v21":"transformer"}[name]

    @staticmethod
    def add_summary(summary):
        v=summary["v22"]
        if "v21" in summary:
            v["speedup_vs_v21"]=v["speedup"]/summary["v21"]["speedup"]
        if "v22_deterministic" in summary:
            v["speedup_vs_v22_deterministic"]=v["speedup"]/summary["v22_deterministic"]["speedup"]
        v["eligible_for_cenn_speedup_claim"]=bool(
            v["eligible_for_latent_speedup_claim"] and "v21" in summary
            and summary["v21"]["all_exact"] and v["speedup_vs_v21"]>1)

    @staticmethod
    def load_or_train(model,tok,device,eos,a):
        import torch
        path=Path(a.checkpoint)
        revision=getattr(model.config,"_commit_hash",None)
        cenn=cenn_settings(a)
        if a.reuse_checkpoint:
            ckpt=torch.load(path,map_location="cpu",weights_only=True)
            if (ckpt.get("schema")!="v22-cenn-1" or ckpt["model"]!=a.model
                    or ckpt["model_revision"]!=revision or ckpt["dtype"]!=a.dtype
                    or ckpt["denoise_steps"]!=a.denoise_steps or ckpt["cenn"]!=cenn):
                raise ValueError("V22 checkpoint model/revision/precision/CeNN/denoising mismatch; retrain or match settings")
            nets={}
            for name,weights in ckpt["weights"].items():
                net=model_for(name,ckpt["architecture"],cenn).to(device)
                net.load_state_dict(weights)
                nets[name]=net.eval()
            print(f"Loaded {path}; held-out metrics: {json.dumps(ckpt['validation'])}",flush=True)
            return nets,ckpt["vocab"],ckpt["validation"],dict(ckpt["architecture"],**cenn),ckpt["preparation_seconds"]
        if path.exists() and not a.overwrite_checkpoint:
            raise FileExistsError(f"{path} exists; use --reuse-checkpoint or --overwrite-checkpoint")
        started=time.monotonic()
        raw=collect(model,tok,device,a.teacher_tokens,a.block,a.teacher_max_new,
                    a.teacher_stride,a.seed,eos)
        vocab=shortlist(raw["train"]["futures"],raw["train"]["anchors"],a.shortlist)
        data=map_data(raw,vocab)
        del raw
        architecture=dict(hidden_size=data["train"]["h"].shape[-1],vocab_size=len(vocab),
                          horizon=a.block,dim=a.dim,zdim=a.zdim,layers=a.layers)
        names=["latent"]
        if a.train_deterministic:
            names.append("deterministic")
        if a.train_transformer_control:
            names.append("transformer")
        nets={}; weights={}; validation={}
        for name in names:
            torch.manual_seed(a.seed)
            net=model_for(name,architecture,cenn).to(device)
            t=time.monotonic()
            v=fit_drafter(net,data,a,device,a.seed,name)
            v.update(parameters=sum(p.numel() for p in net.parameters()),
                     denoiser_parameters=sum(p.numel() for p in net.denoiser.parameters()),
                     train_and_calibrate_seconds=time.monotonic()-t,
                     proposal_latency=measure_proposal(net,data["validation"],a,device))
            if name!="transformer":
                v["feedback_contraction_bound"]=contraction_bound(a.cenn_dt,a.cenn_rho)
                v["feedback_max_row_l1"]=float(net.denoiser.bounded_feedback().detach().abs().sum((1,2)).max())
            validation[name]=v
            print(f"{name} held-out: {json.dumps(v)}",flush=True)
            nets[name]=net.eval()
            weights[name]={k:v.detach().cpu() for k,v in net.state_dict().items()}
        elapsed=time.monotonic()-started
        save_checkpoint(path,dict(schema="v22-cenn-1",model=a.model,model_revision=revision,
            dtype=a.dtype,architecture=architecture,cenn=cenn,vocab=vocab,weights=weights,
            validation=validation,denoise_steps=a.denoise_steps,preparation_seconds=elapsed,
            training_config=vars(a),
            splits={name:dict(tokens=d["tokens"],prompts=d["prompts"],examples=len(d["a"])) for name,d in data.items()}))
        print(f"Checkpoint saved: {path} (preparation {elapsed:.0f}s)",flush=True)
        return nets,vocab,validation,dict(architecture,**cenn),elapsed


if __name__=="__main__":
    shared_main(Experiment())
