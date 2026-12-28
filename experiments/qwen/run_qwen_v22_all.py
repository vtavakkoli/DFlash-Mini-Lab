"""Train V22 and matched controls once; distribute the suites to idle GPUs.

Uses the V20/V21 launcher's physical GPU visibility and idle-process checks,
locking, status.json, and dependency handling. Existing jobs are not stopped.
"""
from experiments.qwen.run_qwen_v20_v21_all import main


def make_tasks(a,folder):
    py=a.python
    checkpoint=folder/"v22-latent.pt"
    base=[py,"-u","run_qwen_v22.py","--gpu","0","--dtype",a.dtype,
          "--denoise-steps",str(a.denoise_steps),"--checkpoint",str(checkpoint)]
    train=base+["--train-only","--train-deterministic","--train-transformer-control",
                "--teacher-tokens",str(a.teacher_tokens),"--train-steps",str(a.train_steps),
                "--calibration-steps",str(a.calibration_steps)]
    tasks=[("v22-train",train)]
    evaluate=base+["--reuse-checkpoint","--compare-deterministic","--compare-transformer-control",
                   "--compare-v19","--train-tokens",str(a.train_tokens)]
    for suite,limit,tokens in (("fast",50,64),("generation",50,256),
                               ("legacy",6,2048),("long",50,512)):
        if a.mode=="smoke":
            limit=min(limit,2)
            tokens=min(tokens,64)
        name="v22-"+suite
        tasks.append((name,evaluate+["--suite",suite,"--limit",str(limit),
                         "--tokens",str(tokens),"--output",str(folder/(name+".json"))]))
    if a.latent_only:
        name="v22-latent-only-generation"
        tasks.append((name,evaluate+["--suite","generation","--source","latent",
                          "--limit","2" if a.mode=="smoke" else "50",
                          "--tokens","64" if a.mode=="smoke" else "256",
                          "--output",str(folder/(name+".json"))]))
    return tasks


if __name__=="__main__":
    main(make_tasks,"v22",__doc__)
