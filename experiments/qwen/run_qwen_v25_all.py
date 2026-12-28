"""V25 launcher: independent profiling + shared checkpoint; idle allocated GPUs only.

Use smoke first, then screen (FastEval-50 and short generation); launch full
confirmation explicitly with the trained screen checkpoint if warranted.
"""
from experiments.qwen.run_qwen_v20_v21_all import main
from experiments.qwen.run_qwen_v25 import METHODS


def add_args(p):
    p.add_argument("--stage",choices=["screen","full"],default="screen",
                   help="Full 50-case confirmation is an explicit second stage")
    p.add_argument("--suites",nargs="+",choices=["fast","generation","long","legacy","confirmation"])
    p.add_argument("--methods",nargs="+",choices=METHODS,
                   default=["v25_greedy","v25_original","v25_parallel","v25_logits","v25_causal","v25_sparse","v25_packed"])
    p.add_argument("--teacher-max-new",type=int,default=256)
    p.add_argument("--teacher-topk",type=int,default=32)
    p.add_argument("--teacher-stride",type=int,default=2)
    p.add_argument("--shortlist",type=int,default=8192)
    p.add_argument("--block",type=int,default=8)
    p.add_argument("--dim",type=int,default=192)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--seed",type=int,default=2501)
    p.add_argument("--finetune-steps",type=int)
    p.add_argument("--min-validation-examples",type=int)
    p.add_argument("--hidden-weight",type=float,default=.5)
    p.add_argument("--teacher-force",type=float,default=.8)
    p.add_argument("--kd-weight",type=float,default=.5)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--spectral-block",type=int,default=8)
    p.add_argument("--spectral-rank",type=int,default=4)
    p.add_argument("--spectral-bits",type=int,default=8)
    p.add_argument("--sparse-backend",choices=["auto","csr","coo"],default="auto")
    p.add_argument("--verify-backend",choices=["auto","original","triton","native"],default="auto")
    p.add_argument("--profile-widths",nargs="+",type=int)
    p.add_argument("--profile-contexts",nargs="+",type=int)
    p.add_argument("--profile-repeats",type=int)
    p.add_argument("--confirmation-repeats",type=int,default=2)
    p.add_argument("--query-interval",type=int,default=8)
    p.add_argument("--min-gain",type=float,default=1.05)
    p.add_argument("--profile-parallel",action=__import__("argparse").BooleanOptionalAction,default=True)
    p.add_argument("--trace-cuda",action="store_true")


def tasks(a,folder):
    smoke=a.mode=="smoke"
    if a.stage=="full" and not smoke and not a.reuse_trained_checkpoint:
        raise ValueError("Full stage requires --reuse-trained-checkpoint from the screening stage")
    if a.stage=="full" and not smoke and a.confirmation_repeats<2:
        raise ValueError("Independent confirmation needs >=2 repeats")
    checkpoint=folder/"v25-latent.pt"
    base=[a.python,"-u","run_qwen_v25.py","--gpu","0","--dtype",a.dtype]
    for key in ("teacher_max_new","teacher_topk","teacher_stride","shortlist","block","dim","layers",
        "batch_size","seed","hidden_weight","teacher_force","kd_weight","temperature","width","spectral_block",
        "spectral_rank","spectral_bits","sparse_backend","verify_backend","query_interval","min_gain"):
        base+=["--"+key.replace("_","-"),str(getattr(a,key))]
    # Shared legacy scheduler supplies default 16k/400; keep defaults intact
    # for smoke; explicit command in README uses larger 65k/2000.
    widths=a.profile_widths or ([2,3,4,5,8,9,16] if smoke else [2,3,4,5,8,9,16,32,64,128])
    contexts=a.profile_contexts or ([64] if smoke else [64,512,2048])
    base+=["--profile-widths",*map(str,widths),"--profile-contexts",*map(str,contexts),
           "--profile-repeats",str(a.profile_repeats or (1 if smoke else 2))]
    train=base+["--checkpoint",str(checkpoint),"--train-only",
          "--teacher-tokens",str(a.teacher_tokens),"--train-steps",str(a.train_steps),
          "--finetune-steps",str(a.finetune_steps or a.train_steps),
          "--calibration-steps",str(a.calibration_steps),
          "--min-validation-examples",str(a.min_validation_examples or (1 if smoke else 1000))]
    result=[("v25-train",train)]
    if a.profile_parallel:
        result.append(("profile-v25",base+["--profile-only","--output",str(folder/"v25-standalone-profile.json")]
            +(["--trace-cuda"] if a.trace_cuda else [])))
    common=base+["--reuse-checkpoint","--checkpoint",str(checkpoint),"--methods",*a.methods]
    suites=a.suites or (["fast","generation"] if a.stage=="screen" else
                        ["fast","generation","long","legacy","confirmation"])
    if "confirmation" in suites and a.stage!="full" and not smoke:
        raise ValueError("Use --stage full for independent confirmation")
    sizes=dict(fast=(50,64),generation=(50 if a.stage=="full" else 10,256),
               long=(50,512),legacy=(6,2048),confirmation=(50,256))
    for suite in dict.fromkeys(suites):
        limit,tokens=sizes[suite]
        if smoke:limit,tokens=min(2,limit),min(64,tokens)
        name="v25-"+suite
        result.append((name,common+["--suite",suite,"--limit",str(limit),"--tokens",str(tokens),
           "--repeats",str(a.confirmation_repeats if suite=="confirmation" and not smoke else 1),
           "--output",str(folder/(name+".json"))]))
    if a.latent_only:
        methods=[m for m in a.methods if m not in ("v19","v20")]
        result.append(("v25-latent-only-generation",base+["--reuse-checkpoint","--checkpoint",str(checkpoint),
            "--methods",*(methods or ["v25_greedy","v25_causal"]),"--suite","generation","--source","latent",
            "--limit","2" if smoke else "50" if a.stage=="full" else "10",
            "--tokens","64" if smoke else "256","--output",str(folder/"v25-latent-only-generation.json")]))
        if a.stage=="full" and not smoke:
            result.append(("v25-latent-only-confirmation",base+["--reuse-checkpoint","--checkpoint",str(checkpoint),
                "--methods",*(methods or ["v25_greedy","v25_causal"]),"--suite","confirmation",
                "--source","latent","--limit","50","--tokens","256","--repeats",str(a.confirmation_repeats),
                "--output",str(folder/"v25-latent-only-confirmation.json")]))
    return result


if __name__=="__main__":
    main(tasks,"v25",__doc__,add_args)
