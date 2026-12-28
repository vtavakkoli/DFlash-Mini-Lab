"""V26 staged GPU launcher. Reuses the existing allocation-aware scheduler."""
import argparse
from experiments.qwen.run_qwen_v20_v21_all import main
from experiments.qwen.run_qwen_v26 import METHODS

CORE=["v26_greedy","v25_reference","v26_prefix","v26_adaptive","v26_shared","v26_sparse","v26_packed"]
ABLATIONS=["v26_greedy","v26_adaptive","v26_eager","v26_no_checkpoint","v26_no_bypass","v26_fixed"]


def add_args(p):
    p.add_argument("--stage",choices=["screen","full"],default="screen")
    p.add_argument("--suites",nargs="+",choices=["fast","generation","long","legacy","confirmation"])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=CORE)
    p.add_argument("--ablations",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--teacher-max-new",type=int,default=256)
    p.add_argument("--teacher-topk",type=int,default=32)
    p.add_argument("--teacher-stride",type=int,default=2)
    p.add_argument("--shortlist",type=int,default=8192)
    p.add_argument("--block",type=int,default=8)
    p.add_argument("--dim",type=int,default=192)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--seed",type=int,default=2601)
    p.add_argument("--finetune-steps",type=int)
    p.add_argument("--min-validation-examples",type=int)
    p.add_argument("--hidden-weight",type=float,default=.5)
    p.add_argument("--teacher-force",type=float,default=.8)
    p.add_argument("--free-weight",type=float,default=.7)
    p.add_argument("--survival-weight",type=float,default=.5)
    p.add_argument("--kd-weight",type=float,default=.5)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--corpus-file")
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--spectral-block",type=int,default=8)
    p.add_argument("--spectral-rank",type=int,default=4)
    p.add_argument("--spectral-bits",type=int,default=8)
    p.add_argument("--sparse-backend",choices=["auto","csr","coo"],default="auto")
    p.add_argument("--verify-backend",choices=["auto","original","triton","native"],default="auto")
    p.add_argument("--checkpoint-mode",choices=["auto","off"],default="auto")
    p.add_argument("--checkpoint-max-width",type=int,default=9)
    p.add_argument("--checkpoint-budget-mb",type=int,default=256)
    p.add_argument("--proposal-backend",choices=["auto","eager","fused"],default="auto")
    p.add_argument("--proposal-profile-repeats",type=int,default=12)
    p.add_argument("--profile-widths",nargs="+",type=int)
    p.add_argument("--profile-contexts",nargs="+",type=int)
    p.add_argument("--profile-repeats",type=int)
    p.add_argument("--confirmation-repeats",type=int,default=2)
    p.add_argument("--query-interval",type=int,default=8)
    p.add_argument("--min-gain",type=float,default=1.05)
    p.add_argument("--profile-parallel",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--trace-cuda",action="store_true")
    p.add_argument("--sync-phases",action="store_true",help="Diagnostic only, ineligible for speed claims")


def tasks(a,folder):
    smoke=a.mode=="smoke"
    if a.stage=="full" and not smoke and not a.reuse_trained_checkpoint:raise ValueError("reuse the screening checkpoint")
    if a.stage=="full" and not smoke and a.confirmation_repeats<2:raise ValueError("confirmation needs two repeats")
    if a.stage=="full" and a.sync_phases:raise ValueError("use unsynchronized phase timings for confirmation")
    checkpoint=folder/"v26-latent.pt"
    base=[a.python,"-u","run_qwen_v26.py","--gpu","0","--dtype",a.dtype]
    for key in ("teacher_max_new","teacher_topk","teacher_stride","shortlist","block","dim","layers","batch_size",
        "seed","hidden_weight","teacher_force","free_weight","survival_weight","kd_weight","temperature","width",
        "spectral_block","spectral_rank","spectral_bits","sparse_backend","verify_backend","checkpoint_mode",
        "checkpoint_max_width","checkpoint_budget_mb","proposal_backend","proposal_profile_repeats","query_interval","min_gain"):
        base+=["--"+key.replace("_","-"),str(getattr(a,key))]
    if a.corpus_file:base+=["--corpus-file",a.corpus_file]
    if a.sync_phases:base+=["--sync-phases"]
    widths=a.profile_widths or ([2,3,4,5,8,9] if smoke else [2,3,4,5,8,9,16,32])
    contexts=a.profile_contexts or ([64] if smoke else [64,512,2048])
    base+=["--profile-widths",*map(str,widths),"--profile-contexts",*map(str,contexts),
           "--profile-repeats",str(a.profile_repeats or (1 if smoke else 2))]
    train=base+["--checkpoint",str(checkpoint),"--train-only",
          "--teacher-tokens",str(a.teacher_tokens),"--train-steps",str(a.train_steps),
          "--finetune-steps",str(a.finetune_steps or a.train_steps),
          "--calibration-steps",str(a.calibration_steps),"--min-validation-examples",str(a.min_validation_examples or (1 if smoke else 1000))]
    result=[("v26-train",train)]
    if a.profile_parallel:
        result.append(("profile-v26",base+["--profile-only","--output",str(folder/"v26-standalone-profile.json")]
            +(["--trace-cuda"] if a.trace_cuda else [])))
    common=base+["--reuse-checkpoint","--checkpoint",str(checkpoint)]
    suites=a.suites or (["fast","generation"] if a.stage=="screen" else ["fast","generation","long","legacy","confirmation"])
    if "confirmation" in suites and a.stage!="full" and not smoke:raise ValueError("use --stage full")
    sizes=dict(fast=(50,64),generation=(50 if a.stage=="full" else 10,256),
               long=(50,512),legacy=(6,2048),confirmation=(50,256))
    for suite in dict.fromkeys(suites):
        limit,tokens=sizes[suite]
        if smoke:limit,tokens=min(2,limit),min(64,tokens)
        name="v26-"+suite
        result.append((name,common+["--methods",*a.methods,"--suite",suite,"--limit",str(limit),"--tokens",str(tokens),
           "--repeats",str(a.confirmation_repeats if suite=="confirmation" and not smoke else 1),
           "--output",str(folder/(name+".json"))]))
    if a.latent_only:
        for suite in (["generation","confirmation"] if a.stage=="full" and not smoke else ["generation"]):
            limit,tokens=sizes[suite]
            if smoke:limit,tokens=2,64
            name="v26-latent-only-"+suite
            result.append((name,common+["--methods",*a.methods,"--suite",suite,"--source","latent",
                "--limit",str(limit),"--tokens",str(tokens),
                "--repeats",str(a.confirmation_repeats if suite=="confirmation" else 1),
                "--output",str(folder/(name+".json"))]))
    if a.ablations:
        # Same prefix checkpoint, same prompts, no retrieval confounder.
        name="v26-ablation-generation"
        result.append((name,common+["--methods",*ABLATIONS,"--suite","generation","--source","latent",
            "--limit","2" if smoke else "50" if a.stage=="full" else "10","--tokens","64" if smoke else "256",
            "--output",str(folder/(name+".json"))]))
    return result

if __name__=="__main__":main(tasks,"v26",__doc__,add_args)
