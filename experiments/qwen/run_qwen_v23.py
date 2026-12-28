"""V23 JPEG-inspired frequency-domain weight compression for speculative drafts.

Dense V21 control, post-training quantized DCT truncation, and a DCT-coefficient
quantization-aware fine-tuned model share the same teacher data and verifier.
Qwen target weights are not compressed. Frequency-domain matmul uses a cached
reduced float matrix; coefficient storage is quantized, not integer execution.
"""
import argparse
import copy
import dataclasses
import json
import time
from pathlib import Path

from experiments.qwen.qwen_v21_latent import make_model, shortlist
from experiments.qwen.qwen_v23_spectral import (SpectralConfig,spectralize,freeze_spectral,
                               refresh_spectral,compression_report)
from experiments.qwen.run_qwen_v21 import (collect,map_data,fit_drafter,validate,save_checkpoint,
                           main as shared_main)
from experiments.qwen.run_qwen_v22 import measure_proposal


def settings(a):
    return SpectralConfig(a.spectral_block,a.spectral_rank,a.head_output_rank,
                          a.spectral_bits,a.frequency_penalty)


def tensor_bytes(net):
    # This measures checkpoint tensor payload, not the torch.save container,
    # allocator padding, transient activations, cached FP32 spectral matrix,
    # or the separately resident uncompressed target model.
    return sum(v.numel()*v.element_size() for v in net.state_dict().values())


def model_for(name,architecture,config):
    net=make_model(**architecture)
    if name in ("latent","ptq"):
        return spectralize(net,config,frozen=True,initialize=False)
    if name=="dense":
        return net
    raise ValueError(f"Unknown V23 checkpoint network: {name}")


def report(net,metrics,data,a,device,compressed,elapsed):
    v=dict(metrics,checkpoint_tensor_bytes=tensor_bytes(net),
           train_and_calibrate_seconds=elapsed,
           proposal_latency=measure_proposal(net,data["validation"],a,device))
    if compressed:
        v["compression"]=compression_report(net)
    return v


class Experiment:
    primary="v23"
    description=__doc__

    @staticmethod
    def add_args(p):
        p.add_argument("--spectral-block",type=int,default=8)
        p.add_argument("--spectral-rank",type=int,default=4)
        p.add_argument("--head-output-rank",type=int,default=0,
            help="0 retains all vocabulary output frequencies; otherwise retain this many")
        p.add_argument("--spectral-bits",type=int,default=8)
        p.add_argument("--frequency-penalty",type=float,default=1.)
        p.add_argument("--finetune-steps",type=int,default=400,
            help="Equal additional training steps for dense and spectral-QAT variants")

    @staticmethod
    def validate_args(p,a):
        try:
            settings(a)
        except ValueError as exc:
            p.error(str(exc))
        if a.finetune_steps<1:
            p.error("--finetune-steps must be positive")
        if a.train_deterministic or a.compare_deterministic:
            p.error("V23 always trains/compares dense, spectral PTQ and spectral QAT; use V21/V22 for zero-latent ablation")

    @staticmethod
    def controls(a,nets,p):
        if not {"latent","ptq","dense"}<=nets.keys():
            p.error("V23 checkpoint is missing one or more spectral/dense controls")
        return ["v23_ptq","v21"]

    @staticmethod
    def network_key(name):
        return {"v23":"latent","v23_ptq":"ptq","v21":"dense"}[name]

    @staticmethod
    def add_summary(summary):
        v=summary["v23"]
        v["speedup_vs_v21"]=v["speedup"]/summary["v21"]["speedup"]
        v["speedup_vs_ptq"]=v["speedup"]/summary["v23_ptq"]["speedup"]
        v["eligible_for_spectral_speedup_claim"]=bool(v["eligible_for_latent_speedup_claim"]
            and summary["v21"]["all_exact"] and v["speedup_vs_v21"]>1)

    @staticmethod
    def load_or_train(model,tok,device,eos,a):
        import torch
        path=Path(a.checkpoint)
        revision=getattr(model.config,"_commit_hash",None)
        config=settings(a)
        spec=dataclasses.asdict(config)
        if a.reuse_checkpoint:
            ckpt=torch.load(path,map_location="cpu",weights_only=True)
            if (ckpt.get("schema")!="v23-spectral-1" or ckpt["model"]!=a.model
                    or ckpt["model_revision"]!=revision or ckpt["dtype"]!=a.dtype
                    or ckpt["denoise_steps"]!=a.denoise_steps or ckpt["spectral"]!=spec):
                raise ValueError("V23 checkpoint model/revision/precision/spectral settings mismatch; retrain or match settings")
            nets={}
            for name,weights in ckpt["weights"].items():
                net=model_for(name,ckpt["architecture"],config).to(device)
                net.load_state_dict(weights)
                if name!="dense":
                    refresh_spectral(net)
                nets[name]=net.eval()
            print(f"Loaded {path}; held-out metrics: {json.dumps(ckpt['validation'])}",flush=True)
            return nets,ckpt["vocab"],ckpt["validation"],dict(ckpt["architecture"],spectral=spec),ckpt["preparation_seconds"]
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

        torch.manual_seed(a.seed)
        dense=make_model(**architecture).to(device)
        t=time.monotonic()
        initial=fit_drafter(dense,data,a,device,a.seed,"dense-initial")
        initial_seconds=time.monotonic()-t
        print(f"dense-initial held-out: {json.dumps(initial)}",flush=True)
        # Common initialization. Dense and QAT independently get the
        # same additional optimization budget and minibatch seed.
        qat=spectralize(copy.deepcopy(dense),config)
        # deepcopy retains eval mode for the parent but fit_drafter sets train().
        fine=argparse.Namespace(**dict(vars(a),train_steps=a.finetune_steps))
        fine_seed=a.seed+1
        metrics={}; nets={}
        t=time.monotonic()
        v=fit_drafter(dense,data,fine,device,fine_seed,"dense-finetuned")
        metrics["dense"]=report(dense,v,data,a,device,False,initial_seconds+time.monotonic()-t)
        nets["dense"]=dense.eval()
        print(f"dense held-out: {json.dumps(metrics['dense'])}",flush=True)

        t=time.monotonic()
        fit_drafter(qat,data,fine,device,fine_seed,"spectral-QAT")
        freeze_spectral(qat)
        v=validate(qat,data["validation"],a.batch_size,device,a.denoise_steps)
        metrics["latent"]=report(qat,v,data,a,device,True,initial_seconds+time.monotonic()-t)
        nets["latent"]=qat.eval()
        print(f"spectral-QAT held-out: {json.dumps(metrics['latent'])}",flush=True)

        # Post-training compression of the final dense control is a separate
        # ablation; only the held-out-from-training hazard fit is repeated.
        t=time.monotonic()
        ptq=spectralize(copy.deepcopy(dense),config,frozen=True)
        calibration_only=argparse.Namespace(**dict(vars(a),train_steps=0))
        v=fit_drafter(ptq,data,calibration_only,device,fine_seed,"spectral-PTQ")
        metrics["ptq"]=report(ptq,v,data,a,device,True,time.monotonic()-t)
        nets["ptq"]=ptq.eval()
        print(f"spectral-PTQ held-out: {json.dumps(metrics['ptq'])}",flush=True)

        for name in ("latent","ptq"):
            metrics[name]["checkpoint_tensor_ratio_vs_dense"]=metrics[name]["checkpoint_tensor_bytes"]/metrics["dense"]["checkpoint_tensor_bytes"]
        weights={name:{k:v.detach().cpu() for k,v in net.state_dict().items()} for name,net in nets.items()}
        elapsed=time.monotonic()-started
        save_checkpoint(path,dict(schema="v23-spectral-1",model=a.model,model_revision=revision,
            dtype=a.dtype,architecture=architecture,spectral=spec,vocab=vocab,weights=weights,
            validation=metrics,initial_dense_validation=initial,denoise_steps=a.denoise_steps,
            preparation_seconds=elapsed,training_config=vars(a),
            splits={name:dict(tokens=d["tokens"],prompts=d["prompts"],examples=len(d["a"])) for name,d in data.items()}))
        # Training-only users can read this single line without loading tensors.
        print(f"V23 final held-out: {json.dumps(metrics)}",flush=True)
        print(f"Checkpoint saved: {path} (preparation {elapsed:.0f}s)",flush=True)
        return nets,vocab,metrics,dict(architecture,spectral=spec),elapsed


if __name__=="__main__":
    shared_main(Experiment())
