"""Train V23.0–V23.3 and matched dense control on one idle GPU, then evaluate."""
from experiments.qwen.run_qwen_v20_v21_all import main
from experiments.qwen.run_qwen_v23_adaptive import Experiment


def add_args(p):
    p.add_argument("--suites",nargs="+",choices=["fast","generation","long","legacy"],
                   default=["fast","generation"])
    p.add_argument("--spectral-block",type=int,default=8)
    p.add_argument("--spectral-rank",type=int,default=4)
    p.add_argument("--spectral-bits",type=int,default=8)
    p.add_argument("--head-output-rank",type=int,default=0)
    p.add_argument("--frequency-penalty",type=float,default=1.)
    p.add_argument("--prefix-decay",type=float,default=.7)
    p.add_argument("--block",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--finetune-steps",type=int)
    p.add_argument("--activation-examples",type=int,default=1024)
    p.add_argument("--min-validation-examples",type=int,default=1)
    p.add_argument("--latent-samples",type=int,default=2)


def make_tasks(a,folder,version="v23_3",runner="run_qwen_v23_adaptive.py",extra=()):
    checkpoint=folder/(version+"-latent.pt")
    base=[a.python,"-u",runner,"--gpu","0","--dtype",a.dtype,
          "--denoise-steps",str(a.denoise_steps),"--checkpoint",str(checkpoint)]
    for key in ("spectral_block","spectral_rank","spectral_bits","head_output_rank",
                "frequency_penalty","prefix_decay","block","batch_size","latent_samples"):
        base+=["--"+key.replace("_","-"),str(getattr(a,key))]
    base+=list(extra)
    train=base+["--train-only","--teacher-tokens",str(a.teacher_tokens),
                "--train-steps",str(a.train_steps),"--finetune-steps",str(a.finetune_steps or a.train_steps),
                "--calibration-steps",str(a.calibration_steps),"--activation-examples",str(a.activation_examples),
                "--min-validation-examples",str(a.min_validation_examples)]
    tasks=[(version+"-train",train)]
    evaluate=base+["--reuse-checkpoint","--compare-v19","--train-tokens",str(a.train_tokens)]
    sizes=dict(fast=(50,64),generation=(50,256),legacy=(6,2048),long=(50,512))
    for suite in dict.fromkeys(a.suites):
        limit,tokens=sizes[suite]
        if a.mode=="smoke":
            limit=min(limit,2); tokens=min(tokens,64)
        name=version+"-"+suite
        tasks.append((name,evaluate+["--suite",suite,"--limit",str(limit),
            "--tokens",str(tokens),"--output",str(folder/(name+".json"))]))
    if a.latent_only:
        name=version+"-latent-only-generation"
        tasks.append((name,evaluate+["--suite","generation","--source","latent",
            "--limit","2" if a.mode=="smoke" else "50","--tokens","64" if a.mode=="smoke" else "256",
            "--output",str(folder/(name+".json"))]))
    return tasks


if __name__=="__main__":
    main(make_tasks,"v23_3",__doc__,add_args)
