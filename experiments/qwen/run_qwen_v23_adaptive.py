"""V23.1–V23.3: adaptive DCT support, orthogonal weight-PCA and activation-aware DCT.

All variants share a dense initialization, prefix-weighted objective, teacher
splits, coefficient budget, optimization budget and original Qwen verifier.
Structured supports retain dense reduced GEMM; unstructured top-K is reported
only as an energy oracle. No Triton or native integer speedup is claimed.
"""
import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

from experiments.qwen.qwen_v21_latent import make_model,shortlist
from experiments.qwen.qwen_v23_spectral import spectralize,freeze_spectral,refresh_spectral
from experiments.qwen.qwen_v23_adaptive import spectralize_adaptive,collect_input_power
from experiments.qwen.run_qwen_v21 import collect,map_data,fit_drafter,validate,save_checkpoint,main as shared_main
from experiments.qwen.run_qwen_v23 import Experiment as FixedExperiment,settings,report

METHODS={"v23_0":"fixed","v23_1":"adaptive","v23_2":"pca","v23_3":"activation","v21":"dense"}


def model_for(name,architecture,config,frozen=False,initialize=True,source=None,power=None):
    net=make_model(**architecture) if source is None else copy.deepcopy(source)
    if name=="dense":
        return net
    if name=="fixed":
        return spectralize(net,config,frozen=frozen,initialize=initialize)
    return spectralize_adaptive(net,config,name,power=power,frozen=frozen,initialize=initialize)


class Experiment:
    primary="v23_3"
    description=__doc__
    methods=METHODS
    schema="v23-adaptive-1"

    @staticmethod
    def build_model(name,architecture,config,a,**kwargs):
        return model_for(name,architecture,config,**kwargs)

    @staticmethod
    def add_args(p):
        FixedExperiment.add_args(p)
        p.add_argument("--prefix-decay",type=float,default=.7,
                       help="Relative loss weights per future position; shared by every model")
        p.add_argument("--activation-examples",type=int,default=1024)
        p.add_argument("--min-validation-examples",type=int,default=1)

    @staticmethod
    def validate_args(p,a):
        FixedExperiment.validate_args(p,a)
        if not math.isfinite(a.prefix_decay) or not 0<a.prefix_decay<=1:
            p.error("--prefix-decay must be in (0,1]")
        if min(a.activation_examples,a.min_validation_examples)<1:
            p.error("positive activation/validation sample counts required")

    @classmethod
    def controls(cls,a,nets,p):
        if set(nets)!=set(cls.methods.values()):
            p.error("adaptive checkpoint missing matched controls")
        return [name for name in cls.methods if name!=cls.primary]

    @classmethod
    def network_key(cls,name):
        return cls.methods[name]

    @classmethod
    def add_summary(cls,summary):
        for method in cls.methods:
            if method=="v21":
                continue
            v=summary[method]
            v["speedup_vs_v21"]=v["speedup"]/summary["v21"]["speedup"]
            v["speedup_vs_v23_0"]=v["speedup"]/summary["v23_0"]["speedup"]
            v["eligible_for_spectral_speedup_claim"]=bool(v["eligible_for_latent_speedup_claim"]
                and summary["v21"]["all_exact"] and v["speedup_vs_v21"]>1)

    @classmethod
    def load_or_train(cls,model,tok,device,eos,a):
        import torch
        path=Path(a.checkpoint)
        revision=getattr(model.config,"_commit_hash",None)
        config=settings(a)
        spec=dataclasses.asdict(config)
        if a.reuse_checkpoint:
            ckpt=torch.load(path,map_location="cpu",weights_only=True)
            if (ckpt.get("schema")!=cls.schema or ckpt["model"]!=a.model
                    or ckpt["model_revision"]!=revision or ckpt["dtype"]!=a.dtype
                    or ckpt["denoise_steps"]!=a.denoise_steps or ckpt["spectral"]!=spec
                    or ckpt["architecture"]["prefix_decay"]!=a.prefix_decay):
                raise ValueError("V23 adaptive checkpoint configuration mismatch; retrain or match settings")
            nets={}
            for name,weights in ckpt["weights"].items():
                net=cls.build_model(name,ckpt["architecture"],config,a,frozen=name!="dense",initialize=False).to(device)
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
        nval=len(raw["validation"]["anchors"])
        if nval<a.min_validation_examples:
            raise ValueError(f"Only {nval} validation windows; increase teacher tokens or lower the requested minimum")
        vocab=shortlist(raw["train"]["futures"],raw["train"]["anchors"],a.shortlist)
        data=map_data(raw,vocab)
        del raw
        architecture=dict(hidden_size=data["train"]["h"].shape[-1],vocab_size=len(vocab),
                          horizon=a.block,dim=a.dim,zdim=a.zdim,layers=a.layers,
                          prefix_decay=a.prefix_decay)
        torch.manual_seed(a.seed)
        source=make_model(**architecture).to(device)
        t=time.monotonic()
        initial=fit_drafter(source,data,a,device,a.seed,"dense-initial")
        initial_seconds=time.monotonic()-t
        print(f"dense-initial held-out: {json.dumps(initial)}",flush=True)
        t=time.monotonic()
        power=collect_input_power(source,data["train"],device,config.block,a.batch_size,
                                  a.activation_examples,a.seed,a.denoise_steps)
        activation_seconds=time.monotonic()-t
        print(f"Activation calibration: TRAIN split only; {min(a.activation_examples,len(data['train']['a']))} windows, {activation_seconds:.2f}s",flush=True)
        fine=argparse.Namespace(**dict(vars(a),train_steps=a.finetune_steps))
        fine_seed=a.seed+1
        metrics={}; nets={}
        names=["dense"]+[name for name in cls.methods.values() if name!="dense"]
        for name in names:
            t=time.monotonic()
            net=cls.build_model(name,architecture,config,a,source=source,power=power)
            setup_seconds=time.monotonic()-t
            fit_drafter(net,data,fine,device,fine_seed,name)
            if name!="dense":
                freeze_spectral(net)
            v=validate(net,data["validation"],a.batch_size,device,a.denoise_steps)
            metrics[name]=report(net,v,data,a,device,name!="dense",
                                 initial_seconds+time.monotonic()-t)
            metrics[name]["basis_setup_seconds"]=setup_seconds
            if name=="activation":
                metrics[name]["activation_calibration_seconds"]=activation_seconds
            nets[name]=net.eval()
            print(f"{name} held-out: {json.dumps(metrics[name])}",flush=True)
        del source
        for name in metrics:
            metrics[name]["checkpoint_tensor_ratio_vs_dense"]=metrics[name]["checkpoint_tensor_bytes"]/metrics["dense"]["checkpoint_tensor_bytes"]
        weights={name:{k:v.detach().cpu() for k,v in net.state_dict().items()} for name,net in nets.items()}
        elapsed=time.monotonic()-started
        save_checkpoint(path,dict(schema=cls.schema,model=a.model,model_revision=revision,
            dtype=a.dtype,architecture=architecture,spectral=spec,vocab=vocab,weights=weights,
            validation=metrics,initial_dense_validation=initial,denoise_steps=a.denoise_steps,
            preparation_seconds=elapsed,training_config=vars(a),
            splits={name:dict(tokens=d["tokens"],prompts=d["prompts"],examples=len(d["a"])) for name,d in data.items()}))
        # Also write a small, directly readable report, even in train-only mode.
        path_metrics=path.with_suffix(".metrics.json")
        tmp=path_metrics.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(metrics=metrics,initial_dense_validation=initial,
            architecture=architecture,spectral=spec,preparation_seconds=elapsed),indent=2))
        tmp.replace(path_metrics)
        print(f"V23 adaptive final held-out: {json.dumps(metrics)}",flush=True)
        print(f"Checkpoint saved: {path} (preparation {elapsed:.0f}s)",flush=True)
        return nets,vocab,metrics,dict(architecture,spectral=spec),elapsed


if __name__=="__main__":
    shared_main(Experiment())
