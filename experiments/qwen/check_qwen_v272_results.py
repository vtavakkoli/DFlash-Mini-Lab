"""Recompute V27.1 research validation gates from saved token IDs and times.
No oracle, short smoke test, or partial suite can establish a speed claim.
"""
import argparse
import collections
import json
import math
import re
from pathlib import Path
from experiments.qwen.qwen_v272_cases import cases,case_digest,repetition
from experiments.qwen.run_qwen_v272 import compare_to_controls
from experiments.qwen.run_qwen_v271 import summarize

PRIMARY="v271_hybrid"

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None

def exact_rows(data,suite,names):
    """Require the frozen identities/duplicates, exact IDs, EOS and timings."""
    if not data or data.get("suite")!=suite or data.get("eos_aware") is not True:
        return False
    if data.get("promptset_sha256")!=case_digest(suite):return False
    tasks=cases(suite)
    reps=data.get("repeats",0);cap=data.get("token_limit",0)
    if not isinstance(reps,int) or not isinstance(cap,int) or reps<(2 if suite=="confirmation" else 1):return False
    if cap<{"confirmation":128,"longform":512,"fast":64}[suite]:return False
    rows=data.get("rows",[])
    expected={(q,group,r) for group,q,_ in tasks for r in range(reps)}
    if len(rows)!=len(expected) or data.get("expected")!=len(expected):return False
    if {(r.get("question"),r.get("category"),r.get("repeat")) for r in rows}!=expected:return False
    eos=set(data.get("environment",{}).get("eos_ids",[]))
    if not eos:return False
    reference={}
    for row in rows:
        ids=row.get("reference_ids")
        if not isinstance(ids,list) or not ids or len(ids)>cap or any(t in eos for t in ids[:-1]):return False
        if ids[-1] not in eos and len(ids)!=cap:return False
        if row.get("repetition")!=repetition(ids,eos,cap):return False
        if reference.setdefault(row["question"],ids)!=ids:return False
        for name in names:
            m=row.get(name,{})
            if (not row.get(name+"_exact") or row.get(name+"_ids")!=ids or m.get("tokens")!=len(ids)
                or not isinstance(m.get("seconds"),(int,float)) or not math.isfinite(m["seconds"]) or m["seconds"]<=0):
                return False
    return True

def timing_gate(rows,summary,controls,threshold):
    from experiments.qwen.run_qwen_v24 import paired_interval
    if not rows or not summary.get(PRIMARY,{}).get("all_exact"):return False
    m=summary[PRIMARY]
    if not (m.get("screened_commits",0)>0 and 0<m.get("target_calls",0)<m.get("baseline_target_calls",0)):return False
    if any(m.get(k,0) for k in ("backend_failures","numerical_mismatches","forced_probes")):return False
    for name in controls:
        if not summary.get(name,{}).get("all_exact"):return False
        ci=paired_interval(rows,PRIMARY,name)
        if not ci or ci["clusters"]<5 or (ci["low"]<=threshold if threshold==1 else ci["low"]<threshold):return False
    return True

def audit(folder):
    ds={suite:read(folder/(suite+".json")) for suite in ("confirmation","fast","longform")}
    c=ds["confirmation"] or {};env=c.get("environment",{});p=env.get("predictor") or {}
    prof=read(folder/"verification.profile.json") or {}
    model=env.get("model","")
    mandatory=["baseline","hf_greedy","v271_local","v271_latent",PRIMARY,"v271_hybrid_full"]
    lookup_names=["lookup_w8","lookup_w32"]
    # Native HF assistance is not a required working baseline for stateful
    # targets. The in-repo assistant is required for 2B/4B comparisons.
    external=lookup_names+([] if model.endswith("0.8B") else ["assistant_w8"])
    required={s:mandatory+(external if s!="fast" else []) for s in ds}
    base_exact={s:exact_rows(d,s,mandatory) for s,d in ds.items()}
    comparator_exact={s:exact_rows(ds[s],s,required[s]) for s in ("confirmation","longform")}
    env_match=bool(env and all(d and d.get("environment")==env for d in ds.values()))
    profile_complete=bool(prof.get("complete"))
    widths=prof.get("checkpoint_widths",[])
    def verified_width(w):
        group=[r for r in prof.get("checkpoint_rows",[]) if r.get("width")==w]
        contexts=c.get("config",{}).get("profile_contexts",[])
        seeds={r.get("seed") for r in group}
        keys={(r.get("context"),r.get("seed"),r.get("accepted")) for r in group}
        expected={(context,seed,k) for context in contexts for seed in seeds for k in range(w)}
        return bool(w in set(map(int,widths)) and len(seeds)==2 and None not in seeds and contexts
            and len(group)==len(keys)==len(expected) and keys==expected
            and all(r.get("exact") and (r.get("p90_seconds") or 0)>0 for r in group))
    wide=profile_complete and all(verified_width(w) for w in (16,32))
    out=dict(model=model,dtype=env.get("dtype"),seed=p.get("seed"),checkpoint=p.get("sha256"),
             schema=p.get("schema"),revision=env.get("resolved_revision"),
             revision_pinned=bool(re.fullmatch(r"[a-fA-F0-9]{40}",env.get("resolved_revision") or "")),
             environment_matched=env_match,profile_complete=profile_complete,checkpoint_widths=widths,wide_checkpoint_pass=wide,
             frozen_exact=base_exact,comparators_exact=comparator_exact,accuracy_pass=False,
             independent_speed_confirmed=False,two_x_confirmed=False,general_purpose_confirmed=False,
             longform_speed_confirmed=False,low_repetition_speed_confirmed=False,learned_contribution_confirmed=False,
             low_repetition_prompts=0,neural_accepted=0,neural_low_repetition_accepted=0,speedup=None,comparison={},limitations=[])
    if not all(base_exact.values()) or not env_match or not profile_complete:
        out["limitations"].append("Incomplete or unmatched frozen token audits/profile.");return out
    fast=summarize(ds["fast"]["rows"],mandatory,ds["fast"]["expected"],"fast")
    out["accuracy_pass"]=bool(fast[PRIMARY]["accuracy"] is not None and
        fast[PRIMARY]["accuracy"]==fast[PRIMARY]["baseline_accuracy"] and fast[PRIMARY]["regressions"]==0 and
        all(isinstance(r.get("baseline_correct"),bool) and isinstance(r.get(PRIMARY+"_correct"),bool) for r in ds["fast"]["rows"]))
    out["accuracy"]=fast[PRIMARY]["accuracy"]
    stats={}
    for suite in ("confirmation","longform"):
        data=ds[suite];rows=data["rows"];names=required[suite] if comparator_exact[suite] else mandatory
        stats[suite]=summarize(rows,names,len(rows),suite)
        out["comparison"][suite]=compare_to_controls(rows,names,len(rows),PRIMARY)
    rows=c["rows"];sm=stats["confirmation"];out["speedup"]=sm[PRIMARY]["speedup"]
    controls=["baseline","hf_greedy"]+external
    out["independent_speed_confirmed"]=bool(out["accuracy_pass"] and comparator_exact["confirmation"] and timing_gate(rows,sm,controls,1))
    out["two_x_confirmed"]=bool(out["independent_speed_confirmed"] and timing_gate(rows,sm,controls,2))
    lr=[r for r in rows if r["repetition"]["stratum"]=="low"]
    out["low_repetition_prompts"]=len({r["question"] for r in lr})
    if out["low_repetition_prompts"]>=25 and comparator_exact["confirmation"]:
        low=summarize(lr,required["confirmation"],len(lr),"stratum")
        out["low_repetition_speed_confirmed"]=timing_gate(lr,low,controls,1)
        out["neural_low_repetition_accepted"]=low[PRIMARY].get("sources",{}).get("direct",{}).get("accepted",0)
        out["learned_contribution_confirmed"]=bool(out["neural_low_repetition_accepted"]>0 and
            timing_gate(lr,low,["v271_local"],1) and out["low_repetition_speed_confirmed"])
    long=ds["longform"]["rows"]
    out["longform_speed_confirmed"]=comparator_exact["longform"] and timing_gate(long,stats["longform"],controls,1)
    out["general_purpose_confirmed"]=bool(out["independent_speed_confirmed"] and out["low_repetition_speed_confirmed"] and out["longform_speed_confirmed"])
    out["neural_accepted"]=sm[PRIMARY].get("sources",{}).get("direct",{}).get("accepted",0)
    # Learned contribution is measured against the same hybrid's retrieval-only
    # ablation, not against an oracle or the unoptimized model.
    out["learned_contribution_confirmed"]=bool(out["learned_contribution_confirmed"] and timing_gate(rows,sm,["v271_local"],1))
    if not all(comparator_exact.values()):out["limitations"].append("Required standard lookup/assistant controls unavailable or inexact.")
    if not out["revision_pinned"]:out["limitations"].append("Immutable target snapshot not identified.")
    if not out["wide_checkpoint_pass"]:out["limitations"].append("Width 16/32 not both admitted.")
    if model.endswith("0.8B"):out["limitations"].append("No smaller assistant configured for 0.8B.")
    out["limitations"].append("No external engine (vLLM/EAGLE/DFlash) performance claim; custom controls use the same target verifier.")
    return out

def multi_seed(audits):
    groups=collections.defaultdict(list)
    for a in audits:
        if a["model"]:groups[a["model"],a["dtype"]].append(a)
    for (model,dtype),group in groups.items():
        valid=[x for x in group if x["schema"]=="v271-shared-prefix-2" and x["revision_pinned"] and x["checkpoint"]]
        # Never choose the fastest duplicate seed. Require all supplied
        # independent improved-predictor runs to meet the same gate.
        revisions={x["revision"] for x in valid};seeds={x["seed"] for x in valid};hashes={x["checkpoint"] for x in valid}
        independent=len(valid)>=3 and len(valid)==len(seeds)==len(hashes) and len(revisions)==1
        yield dict(model=model,dtype=dtype,seeds=sorted(seeds),matched_revision=len(revisions)==1,
                   three_seed_general_purpose=bool(independent and all(x["general_purpose_confirmed"] for x in valid)),
                   three_seed_two_x=bool(independent and all(x["general_purpose_confirmed"] and x["two_x_confirmed"] for x in valid)),
                   three_seed_learned_contribution=bool(independent and all(x["learned_contribution_confirmed"] for x in valid)))

def show(root):
    print("\n==",root,"==");status=read(root/"status.json")
    if status:print("Running:",status.get("running"),"Queued:",status.get("queued"),"Finished:",[(r["name"],r["status"]) for r in status["results"]])
    for f in sorted(root.glob("*-predictor.metrics.json")):
        d=read(f) or {}
        for name,m in d.get("validation",{}).items():
            print(f"{f.name} {name}: prefix={m.get('mean_accepted_prefix')} first={m.get('first_token_agreement')} coverage={m.get('shortlist_coverage')} n={m.get('examples')}")
        if d.get("reference_validation"):print("  old predictor same windows:",d["reference_validation"])
    folders=sorted(root.glob("*-eval")) if not (root/"environment.json").exists() else [root]
    result=[]
    for f in folders:
        print("\n",f.name);prof=read(f/"verification.profile.json") or {}
        print("Profile complete:",prof.get("complete"),"rows:",len(prof.get("rows",[])),"checkpoint widths:",prof.get("checkpoint_widths"))
        for suite in ("oracle","fast","confirmation","longform"):
            data=read(f/(suite+".json"))
            if not data:continue
            print(suite)
            for name,m in data.get("summary",{}).items():
                speed=m.get("speedup");speed=f"{speed:.3f}x" if speed is not None else "N/A"
                print(f"  {name:28} {m.get('completed',0)}/{m.get('expected',0)} exact={m.get('all_exact')} speed={speed} accepted={m.get('accepted',0)} direct={m.get('sources',{}).get('direct',{}).get('accepted',0)} acc={m.get('accuracy')}")
            if data.get("unavailable"):print("  Unavailable:",data["unavailable"])
            for name,st in data.get("strata",{}).items():
                m=st["summary"].get(PRIMARY,{})
                print(f"  {name}: {st['prompts']} prompts, {st['tokens']} tokens, hybrid speed={m.get('speedup')}")
        if (f/"confirmation.json").is_file() and (f/"finished.json").is_file():
            a=audit(f);result.append(a);print("Independent gate:",json.dumps({k:v for k,v in a.items() if k!="comparison"},sort_keys=True))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("runs",nargs="+",type=Path);a=p.parse_args()
    all_audits=[]
    for root in a.runs:all_audits+=show(root)
    for m in multi_seed(all_audits):print("Multi-seed:",json.dumps(m,sort_keys=True))

if __name__=="__main__":main()
