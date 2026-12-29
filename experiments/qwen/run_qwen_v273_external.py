"""Optional vLLM comparator against frozen V27.3 EOS-aware prompt/reference IDs.

Requires a separately installed compatible vLLM environment; no automatic
installation. Distinct engine precision or mismatched IDs cannot substantiate
a matched exact-decoding speed claim.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from experiments.qwen.qwen_v24_train import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=["greedy","ngram","mtp"],default="greedy")
    p.add_argument("--speculative-tokens",type=int,default=7)
    p.add_argument("--gpu-memory-utilization",type=float,default=.8)
    a=p.parse_args()
    if a.output.exists():p.error("output already exists")
    if a.speculative_tokens<1 or not 0<a.gpu_memory_utilization<1:p.error("invalid options")
    data=json.loads(a.reference.read_text());env=data["environment"];rows=data["rows"]
    if len(rows)!=data["expected"] or not rows:p.error("reference incomplete")
    if not env.get("revision"):p.error("reference must identify resolved Hub revision")
    d=dict(reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),environment=env,
           engine="vLLM",mode=a.mode,speculative_tokens=a.speculative_tokens,rows=[],status="running")
    def save():
        r=d["rows"];complete=len(r)==data["expected"]
        d["summary"]=dict(completed=len(r),expected=data["expected"],all_exact=complete and all(x["exact"] for x in r),
            seconds=sum(x["seconds"] for x in r),tokens=sum(len(x["ids"]) for x in r))
        if complete and d["summary"]["all_exact"] and d.get("observed_gpu")==env.get("gpu") and d.get("observed_dtype")==env.get("dtype") and all(x["methods"]["baseline"].get("exact") for x in rows):
            d["summary"]["speed_vs_reference_greedy"]=sum(x["methods"]["baseline"]["seconds"] for x in rows)/d["summary"]["seconds"]
        atomic_json(a.output,d)
    try:
        import vllm,torch
        from vllm import LLM,SamplingParams
        d["engine_version"]=vllm.__version__
        d["observed_gpu"]=torch.cuda.get_device_name(0)
        d["torch_version"]=str(torch.__version__)
        d["cuda_version"]=torch.version.cuda
        spec=None if a.mode=="greedy" else dict(method=a.mode,num_speculative_tokens=a.speculative_tokens)
        if a.mode=="ngram":spec.update(prompt_lookup_min=1,prompt_lookup_max=4)
        limit=max(len(x["prompt_ids"])+x["max_tokens"] for x in rows)
        kwargs=dict(model=env["model"],revision=env["revision"],tokenizer_revision=env["revision"],
            dtype=env["dtype"],tensor_parallel_size=1,max_model_len=limit,enable_prefix_caching=False,
            max_num_seqs=1,gpu_memory_utilization=a.gpu_memory_utilization)
        if spec is not None:kwargs["speculative_config"]=spec
        d["settings"]=kwargs
        llm=LLM(**kwargs)
        engine=llm.llm_engine
        cfg=getattr(engine,"model_config",None) or getattr(getattr(engine,"vllm_config",None),"model_config",None)
        actual=getattr(cfg,"dtype",None)
        d["observed_dtype"]=str(actual).removeprefix("torch.") if actual is not None else None
        def run(ids,n):
            params=SamplingParams(temperature=0,max_tokens=n,stop_token_ids=env["eos_ids"],
                ignore_eos=False,detokenize=False)
            t=time.perf_counter()
            result=llm.generate([{"prompt_token_ids":ids}],params,use_tqdm=False)
            return list(result[0].outputs[0].token_ids),time.perf_counter()-t
        run([1],8)
        started=time.monotonic()
        for i,row in enumerate(rows):
            y,seconds=run(row["prompt_ids"],row["max_tokens"])
            d["rows"].append(dict(prompt_id=row["prompt_id"],repeat=row["repeat"],topic=row["topic"],
                ids=y,seconds=seconds,exact=y==row["reference_ids"]))
            save();print(f"{a.mode} {i+1}/{len(rows)} ETA={(time.monotonic()-started)*(len(rows)-i-1)/(i+1):.0f}s exact={y==row['reference_ids']}",flush=True)
        d["status"]="complete";save()
    except Exception as exc:
        d["status"]="unsupported_or_failed";d["error"]=f"{type(exc).__name__}: {exc}";save()
        print(d["error"],flush=True);raise SystemExit(2)
    if not d["summary"]["all_exact"]:raise SystemExit(2)

if __name__=="__main__":main()
