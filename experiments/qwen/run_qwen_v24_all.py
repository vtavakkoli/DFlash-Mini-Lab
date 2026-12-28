"""Run V24 stages on idle allocated GPUs, with a shared direct-KD checkpoint."""
from experiments.qwen.run_qwen_v20_v21_all import main
from experiments.qwen.run_qwen_v24 import METHODS


def add_args(p):
    p.add_argument("--suites",nargs="+",choices=["fast","generation","long","legacy","confirmation"],
                   default=["fast","generation","long","legacy","confirmation"])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--finetune-steps",type=int)
    p.add_argument("--teacher-max-new",type=int,default=192)
    p.add_argument("--teacher-topk",type=int,default=32)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--kd-weight",type=float,default=.5)
    p.add_argument("--shortlist",type=int,default=8192)
    p.add_argument("--block",type=int,default=8)
    p.add_argument("--dim",type=int,default=192)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--seed",type=int,default=2021)
    p.add_argument("--min-validation-examples",type=int,default=1)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--spectral-block",type=int,default=8)
    p.add_argument("--spectral-rank",type=int,default=4)
    p.add_argument("--spectral-bits",type=int,default=8)
    p.add_argument("--sparse-backend",choices=["auto","coo","csr"],default="auto")
    p.add_argument("--profile-widths",nargs="+",type=int)
    p.add_argument("--profile-contexts",nargs="+",type=int)
    p.add_argument("--profile-repeats",type=int)
    p.add_argument("--confirmation-repeats",type=int,default=2)
    p.add_argument("--min-gain",type=float,default=1.05)
    p.add_argument("--query-interval",type=int,default=8)
    p.add_argument("--explore-retrieval",type=int,default=0)
    p.add_argument("--diagnostic-probes",type=int,default=1,
                   help="Per-question forced neural proposals only in latent-only diagnostic, not confirmation")
    p.add_argument("--profile-parallel",action="store_true",help="Additional standalone profile diagnostic on an idle GPU")


def tasks(a,folder):
    checkpoint=folder/"v24-latent.pt"
    base=[a.python,"-u","run_qwen_v24.py","--gpu","0","--dtype",a.dtype]
    for key in ("teacher_max_new","teacher_topk","temperature","kd_weight","shortlist","block",
                "dim","layers","batch_size","seed","width","spectral_block","spectral_rank",
                "spectral_bits","sparse_backend","min_gain","query_interval","explore_retrieval"):
        base+=["--"+key.replace("_","-"),str(getattr(a,key))]
    smoke=a.mode=="smoke"
    widths=a.profile_widths or ([2,3,4,5,8,16] if smoke else [2,3,4,5,6,7,8,9,16,32,64,128])
    contexts=a.profile_contexts or ([64] if smoke else [64,512,2048])
    base+=["--profile-widths",*map(str,widths),"--profile-contexts",*map(str,contexts),
           "--profile-repeats",str(a.profile_repeats or (1 if smoke else 2))]
    train=base+["--checkpoint",str(checkpoint),"--train-only",
          "--teacher-tokens",str(a.teacher_tokens),"--train-steps",str(a.train_steps),
          "--finetune-steps",str(a.finetune_steps or a.train_steps),
          "--calibration-steps",str(a.calibration_steps),"--min-validation-examples",str(a.min_validation_examples)]
    result=[("v24-train",train)]
    if a.profile_parallel:
        # Non-v24- prefix identifies an independent task in the shared scheduler.
        result.append(("profile-v24",base+["--profile-only","--output",str(folder/"v24-standalone-profile.json")]))
    common=base+["--reuse-checkpoint","--checkpoint",str(checkpoint),"--methods",*a.methods]
    sizes=dict(fast=(50,64),generation=(50,256),long=(50,512),legacy=(6,2048),confirmation=(50,256))
    for suite in dict.fromkeys(a.suites):
        limit,tokens=sizes[suite]
        if smoke:limit,tokens=min(2,limit),min(64,tokens)
        name="v24-"+suite
        result.append((name,common+["--suite",suite,"--limit",str(limit),"--tokens",str(tokens),
           "--repeats",str(a.confirmation_repeats if suite=="confirmation" and not smoke else 1),
           "--output",str(folder/(name+".json"))]))
    if a.latent_only:
        name="v24-latent-only-generation"
        # Retrieval-only historical controls remain combined; omit those from
        # this ablation to isolate direct prediction and cache strategies.
        ablation=[m for m in a.methods if m not in ("v19","v20")]
        result.append((name,base+["--reuse-checkpoint","--checkpoint",str(checkpoint),
            "--methods",*(ablation or ["v24_greedy","v24_sparse"]),"--suite","generation",
            "--source","latent","--explore-neural",str(a.diagnostic_probes),
            "--limit","2" if smoke else "50","--tokens","64" if smoke else "256",
            "--output",str(folder/(name+".json"))]))
    return result


if __name__=="__main__":
    main(tasks,"v24",__doc__,add_args)
