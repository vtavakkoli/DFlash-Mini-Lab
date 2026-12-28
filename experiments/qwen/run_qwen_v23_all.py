"""Train V23 and matched dense/PTQ controls once, then evaluate on idle GPUs."""
from experiments.qwen.run_qwen_v20_v21_all import main


def make_tasks(a,folder):
    checkpoint=folder/"v23-latent.pt"
    base=[a.python,"-u","run_qwen_v23.py","--gpu","0","--dtype",a.dtype,
          "--denoise-steps",str(a.denoise_steps),"--checkpoint",str(checkpoint)]
    train=base+["--train-only","--teacher-tokens",str(a.teacher_tokens),
                "--train-steps",str(a.train_steps),"--finetune-steps",str(a.train_steps),
                "--calibration-steps",str(a.calibration_steps)]
    tasks=[("v23-train",train)]
    evaluate=base+["--reuse-checkpoint","--compare-v19","--train-tokens",str(a.train_tokens)]
    for suite,limit,tokens in (("fast",50,64),("generation",50,256),
                               ("legacy",6,2048),("long",50,512)):
        if a.mode=="smoke":
            limit=min(limit,2); tokens=min(tokens,64)
        name="v23-"+suite
        tasks.append((name,evaluate+["--suite",suite,"--limit",str(limit),
            "--tokens",str(tokens),"--output",str(folder/(name+".json"))]))
    if a.latent_only:
        name="v23-latent-only-generation"
        tasks.append((name,evaluate+["--suite","generation","--source","latent",
            "--limit","2" if a.mode=="smoke" else "50","--tokens","64" if a.mode=="smoke" else "256",
            "--output",str(folder/(name+".json"))]))
    return tasks


if __name__=="__main__":
    main(make_tasks,"v23",__doc__)
