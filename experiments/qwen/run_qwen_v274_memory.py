"""Controlled checkpoint-kernel DRAM counter probe, separate from latency tests."""
import argparse
from pathlib import Path
from experiments.qwen.qwen_v24_train import atomic_json
from experiments.qwen.qwen_v273_ablation import chunk_round

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True);p.add_argument("--revision",required=True)
    p.add_argument("--mode",choices=["dense","chunk4","chunk8"],required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.qwen.run_qwen_v20 import make_snapshotter
    from experiments.qwen.qwen_v24_decode import TargetForward
    from experiments.qwen.qwen_v26_checkpoint import PrefixCheckpointer
    torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda:0");sync=lambda:torch.cuda.synchronize(device)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,dtype=torch.float32).to(device).eval()
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
    ids=tok("An independent calibration example describes a small optical instrument and its measurements.",
            return_tensors="pt").input_ids.to(device)
    raw=TargetForward(model,device,False,False)
    with torch.inference_mode():
        snapshot=make_snapshotter(model,ids,"auto");cp=PrefixCheckpointer(model,device,snapshot,1024)
        base,p,_=raw(ids[0].tolist(),None,False);truth=[p[-1]]
        ref,_=snapshot.clone(base)
        for _ in range(32):
            ref,p,_=raw([truth[-1]],ref,False);truth.append(p[-1])
        del ref
        block=list(truth[:32]);block[9]=1 if truth[9]==0 else 0
        def trial():
            if a.mode=="dense":return cp.round(base,block,sync)
            return chunk_round(base,block,raw,cp.round,{2,4,8},int(a.mode[5:]),sync)
        def audit(result):
            _,good,nxt,_,metrics=result
            if good!=9 or nxt!=truth[good] or block[:good]!=truth[:good]:raise RuntimeError("controlled prefix mismatch")
            restored,_=snapshot.clone(result[0]);anchor=nxt
            for j in range(3):
                restored,p,_=raw([anchor],restored,False);anchor=p[-1]
                if anchor!=truth[good+j+1]:raise RuntimeError("continuation mismatch")
            return metrics
        # Warm JIT and audit outside the hardware counter range.
        audit(trial());sync()
        torch.cuda.nvtx.range_push("v274-memory")
        try:result=trial();sync()
        finally:torch.cuda.nvtx.range_pop()
        metrics=audit(result)
    atomic_json(a.output,dict(model=a.model,revision=a.revision,mode=a.mode,dtype="float32",
        exact=True,accepted_including_anchor=9,block_width=32,gpu=torch.cuda.get_device_name(device),
        metrics=metrics,note="Controlled rejection, checkpoint-kernel range only. Hardware profiler is not a wall-clock benchmark."))
    print("Controlled counter probe exact",a.mode,flush=True)

if __name__=="__main__":main()
