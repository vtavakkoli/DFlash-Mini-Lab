"""Audit raw token IDs and produce paper evidence, including absent evidence."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from experiments.qwen.qwen_v273_ablation import paired
from experiments.qwen.qwen_v24_train import atomic_json

def load(p):
    try:return json.loads(Path(p).read_text())
    except (OSError,ValueError):return None

def exact_row(row, name):
    x=row.get("methods",{}).get(name,{})
    ids=row.get("reference_ids")
    t=x.get("seconds")
    return (isinstance(ids,list) and bool(ids) and x.get("ids")==ids
        and x.get("exact") is True and isinstance(t,(int,float)) and math.isfinite(t) and t>0
        and not x.get("error") and not x.get("backend_failures") and not x.get("numerical_mismatches"))

def valid_matrix(d):
    rows=d.get("rows",[]);expected=d.get("expected",0)
    return bool(expected>0 and len(rows)==expected
        and len({(x.get("prompt_id"),x.get("repeat")) for x in rows})==expected
        and all(isinstance(x.get("reference_ids"),list) and x["reference_ids"]
          and isinstance(x.get("prompt_ids"),list) and isinstance(x.get("topic"),str) for x in rows))

def audit(d):
    rows=d.get("rows",[]);expected=d.get("expected",0);matrix=valid_matrix(d)
    names=list(d.get("summary",{}).get("methods",{}))
    if not names:names=sorted({n for r in rows for n in r.get("methods",{})})
    checked={}
    for name in names:
        good=[r["methods"][name] for r in rows if exact_row(r,name)]
        def maximum(key):
            return max(x[key] for x in good) if good and all(key in x for x in good) else None
        def total(key):
            return sum(x[key] for x in good) if good and all(key in x for x in good) else None
        checked[name]=dict(exact_requests=len(good),complete_exact=matrix and len(good)==expected,
          peak_record_bytes=maximum("peak_record_bytes"),peak_allocated_bytes=maximum("peak_allocated_bytes"),
          peak_reserved_bytes=maximum("peak_reserved_bytes"),peak_allocated_delta_bytes=maximum("peak_allocated_delta_bytes"),
          record_written_bytes=total("record_write_bytes"),record_restore_bytes=total("record_restore_read_bytes"),
          accuracy=sum(x["correct"] for x in good)/len(good) if good and all("correct" in x for x in good) else None,
          accepted=sum(x.get("accepted",0) for x in good),commits=sum(x.get("checkpoint_commits",0) for x in good))
    # Recompute comparisons only after independent raw-ID audit.
    def compare(name,ctrl,trace=False):
        if not (checked.get(name,{}).get("complete_exact") and checked.get(ctrl,{}).get("complete_exact")):
            return dict(comparable=False)
        if trace and not all(isinstance(r["methods"][name].get("trace"),str)
              and r["methods"][name]["trace"]==r["methods"][ctrl].get("trace") for r in rows):
            return dict(comparable=False,reason="missing or divergent proposal trace")
        return paired(rows,name,ctrl,expected,trace)
    comparisons={n+"_vs_baseline":compare(n,"baseline") for n in names if n!="baseline"}
    for w in (8,32):
        for n in ("checkpoint","chunk4","chunk8","adaptive"):
            for c in ("full","record_replay","checkpoint","chunk4","chunk8"):
                a,b=f"{n}_w{w}",f"{c}_w{w}"
                if a!=b and a in names and b in names:comparisons[a+"_vs_"+b]=compare(a,b,True)
    strata={}
    for label in ("low","medium","high","eos_terminated","length_limited"):
        group=[r for r in rows if r.get("repetition",{}).get("stratum")==label or r.get("repetition",{}).get(label) is True]
        if group and matrix:
            strata[label]=dict(rows=len(group),prompts=len({r["prompt_id"] for r in group}),
             speed={n:paired(group,n,"baseline",len(group)) for n in names
                if all(exact_row(r,n) and exact_row(r,"baseline") for r in group)})
    return dict(suite=d.get("suite"),environment=d.get("environment"),expected=expected,observed=len(rows),
                matrix_complete=matrix,methods=checked,comparisons=comparisons,strata=strata)

def external_audit(d,ref,reference_hash):
    rows=ref.get("rows",[]);other=d.get("rows",[])
    index={(r.get("prompt_id"),r.get("repeat")):r for r in other}
    env=ref.get("environment",{});settings=d.get("settings",{})
    same_config=(d.get("reference_sha256")==reference_hash and d.get("observed_gpu")==env.get("gpu")
        and d.get("observed_dtype")==env.get("dtype")
        and bool(env.get("revision")) and settings.get("model")==env.get("model")
        and settings.get("revision")==env["revision"] and settings.get("dtype")==env.get("dtype")
        and settings.get("max_num_seqs")==1 and settings.get("tensor_parallel_size")==1
        and settings.get("enable_prefix_caching") is False)
    exact=sum(index.get((r["prompt_id"],r["repeat"]),{}).get("ids")==r["reference_ids"] for r in rows)
    valid=bool(valid_matrix(ref) and len(index)==len(other)==len(rows)==exact and same_config
        and d.get("status")=="complete" and all(isinstance(x.get("seconds"),(int,float))
          and math.isfinite(x["seconds"]) and x["seconds"]>0 for x in other))
    result=dict(mode=d.get("mode"),status=d.get("status"),error=d.get("error"),expected=len(rows),observed=len(other),
                exact_requests=exact,matched_config=same_config,eligible=valid,comparisons={})
    if valid:
        # Match row by identity; compare wall clock, same EOS-inclusive IDs.
        for name in ("baseline","hf_greedy","checkpoint_w32","chunk4_w32","chunk8_w32"):
            if not all(exact_row(r,name) for r in rows):continue
            joined=[]
            for r in rows:
                x=index[(r["prompt_id"],r["repeat"])]
                joined.append(dict(r,methods={"vllm":dict(x,exact=True),"control":r["methods"][name]}))
            result["comparisons"]["vllm_vs_"+name]=paired(joined,"vllm","control",len(rows))
    return result

def dram_counters(path):
    totals={};units={"byte":1,"bytes":1,"Kbyte":1000,"Mbyte":1e6,"Gbyte":1e9,"KiB":1024,"MiB":1024**2}
    try:
        # Nsight CSV starts with informational lines; locate actual header.
        lines=Path(path).read_text().splitlines()
        header=next(i for i,s in enumerate(lines) if '"Metric Name"' in s and '"Metric Value"' in s)
        for r in csv.DictReader(lines[header:]):
            metric=r.get("Metric Name","")
            if metric not in ("dram__bytes_read.sum","dram__bytes_write.sum"):continue
            unit=r.get("Metric Unit","")
            if unit not in units:return None
            value=float(r["Metric Value"].replace(",",""))*units[unit]
            if not math.isfinite(value) or value<0:return None
            totals[metric]=totals.get(metric,0)+value
    except (OSError,ValueError,TypeError,KeyError,StopIteration):return None
    return totals if len(totals)==2 else None

def write_report(root):
    root=Path(root);status=load(root/"status.json") or {};plan=load(root/"plan.json") or {}
    jobs=status.get("jobs",[]);records={};precision={};external={};memory={}
    ext_ref=None
    for j in jobs:
        path=Path(j["output"])
        if j["kind"] in ("bench","reuse","bf16"):
            for suite in ("confirmation","fast","longform"):
                d=load(path/(suite+".json"))
                if d:records[f"{j['name']}/{suite}"]=audit(d)
            p=load(path/"precision.diagnostics.json")
            if p:precision[j["name"]]=p
            if j["name"]=="2b-original-confirm-seed27301":ext_ref=path/"confirmation.json"
        if j["kind"]=="ncu":
            d=load(path);c=dram_counters(root/(j["name"]+".csv"))
            memory[j["name"]]=dict(status=j["status"],controlled_probe=d,
                hardware_counters=c if d and d.get("exact") and j["status"]=="passed" else None)
    if ext_ref and ext_ref.is_file():
        ref=load(ext_ref);h=hashlib.sha256(ext_ref.read_bytes()).hexdigest()
        if ref:
            for j in jobs:
                if j["kind"]=="external":
                    d=load(j["output"])
                    external[j["name"]]=external_audit(d,ref,h) if d else dict(status=j["status"],reason=j["reason"],eligible=False)
    seeds=(27301,27302,27303)
    def suite_records(suite,prefix):
        return [records.get(prefix.format(seed=s)+"/"+suite,{}) for s in seeds]
    original=suite_records("confirmation","2b-original-confirm-seed{seed}")
    fast=suite_records("fast","2b-fast-seed{seed}");long=suite_records("longform","2b-longform-seed{seed}")
    adaptive=suite_records("confirmation","2b-adaptive-confirm-seed{seed}")
    def full(items,n,method="chunk4_w32"):
        return all(r.get("expected")==n and r.get("matrix_complete") and r.get("methods",{}).get(method,{}).get("complete_exact") for r in items)
    def full_core(items,n):
        core=["baseline","hf_greedy"]+[f"{m}_w{w}" for w in (8,32)
            for m in ("full","checkpoint","record_replay","chunk4","chunk8")]
        return all(full(items,n,m) for m in core)
    def recovery(items):
        return all(r.get("comparisons",{}).get("checkpoint_w32_vs_record_replay_w32",{}).get("recovery_gain_screen") is True for r in items)
    def faster(items,method,control):
        return all(r.get("comparisons",{}).get(f"{method}_vs_{control}",{}).get("interval",{}).get("low",0)>1 for r in items)
    screens=dict(original_300_exact=full_core(original,100),fast_300_exact=full_core(fast,100),
        longform_120_exact=full_core(long,40),same_kernel_recovery_gain_all_original_seeds=recovery(original),
        chunk4_greedy_gain_all_original_seeds=faster(original,"chunk4_w32","baseline"),
        adaptive_beats_fixed_chunk4_all_seeds=full(adaptive,100,"adaptive_w32") and faster(adaptive,"adaptive_w32","chunk4_w32")
            and all(r["methods"]["adaptive_w32"]["commits"]>0 for r in adaptive),
        measured_total_memory_reduction_all_fast_seeds=all(
            (r.get("methods",{}).get("chunk4_w32",{}).get("peak_allocated_bytes") or float("inf")) <
            (r.get("methods",{}).get("checkpoint_w32",{}).get("peak_allocated_bytes") or 0)
            and full([r],100,"chunk4_w32") and full([r],100,"checkpoint_w32") for r in fast),
        second_model_all_suites=all(full(suite_records(s,"0.8b-transfer-seed{seed}"),n) for s,n in (("fast",100),("confirmation",100),("longform",40))),
        bf16_validated=full([records.get("2b-bf16-confirm/confirmation",{})],100),
        external_matched=any(x.get("eligible") for x in external.values()),
        hardware_dram_counters_all_modes=len(memory)==3 and all(x.get("hardware_counters") for x in memory.values()))
    evidence=dict(protocol="v274",plan=plan,jobs=jobs,screens=screens,records=records,precision=precision,external=external,
                  controlled_memory=memory,limitations=["Seeds randomize order; repeated prompts are not independent samples.",
                    "Checkpoint record bytes are not total VRAM or hardware traffic.", "External timing is a batch-one engine comparison, not serving throughput.",
                    "Unsupported or incomplete routes cannot substantiate exact-decoding acceleration."])
    atomic_json(root/"paper-evidence.json",evidence)
    lines=["# V27.4 evidence report","","Screens (not publication acceptance scores):",""]
    lines.extend(f"- {'PASS' if v else 'NOT ESTABLISHED'}: {k}" for k,v in screens.items())
    lines.extend(["","| Run/suite | Method | Exact requests | Speed vs greedy | Record MiB | Peak allocated MiB |",
                  "|---|---|---:|---:|---:|---:|"])
    def mib(v):return f"{v/1024**2:.2f}" if v is not None else "n/a"
    for label,r in records.items():
        for name,x in r["methods"].items():
            c=r["comparisons"].get(name+"_vs_baseline",{});speed=c.get("speedup")
            lines.append(f"| {label} | {name} | {x['exact_requests']}/{r['expected']} | {f'{speed:.3f}x' if speed else 'n/a'} | {mib(x['peak_record_bytes'])} | {mib(x['peak_allocated_bytes'])} |")
    lines.extend(["","See paper-evidence.json for paired cluster intervals, complete raw audit counts, precision diagnostics, and counter scope.",
                  "",*["- "+s for s in evidence["limitations"]]])
    (root/"paper-evidence.md").write_text("\n".join(lines)+"\n")
    return evidence

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);a=p.parse_args()
    if not (a.folder/"status.json").exists():p.error("campaign status unavailable")
    d=write_report(a.folder)
    print(json.dumps(d["screens"],indent=2));print(a.folder/"paper-evidence.md")

if __name__=="__main__":main()
