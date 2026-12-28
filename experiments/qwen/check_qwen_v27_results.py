"""Report V27 diagnostics, pilot admission and independent multi-seed claims."""
import argparse
import json
from pathlib import Path
from experiments.qwen.run_qwen_v27_all import audit,pilot_admission

def seed_result(acc,gen,model,dtype,seed,cap):
    name=f"v27_{cap}";ea=acc.get("environment",{});eg=gen.get("environment",{})
    ca=acc.get("config",{});cg=gen.get("config",{});m=gen.get("summary",{}).get(name,{})
    a=acc.get("summary",{}).get(name,{})
    policy=("horizon","caps","verify_backend","margin_factor","min_gain","query_interval","proposal_backend",
            "profile_contexts","profile_repeats","calibration_prompts","calibration_offset","strict")
    h=ea.get("checkpoint_sha256");training=ea.get("training_config") or {};corpus=ea.get("corpus") or {}
    same=bool(h and h==eg.get("checkpoint_sha256") and all(e.get("model")==model and e.get("dtype")==dtype
        and (e.get("training_config") or {}).get("seed")==seed for e in (ea,eg))
        and ea.get("model_revision")==eg.get("model_revision") and ea.get("requested_revision")==eg.get("requested_revision")
        and all(ca.get(k)==cg.get(k) for k in policy) and training==eg.get("training_config")
        and corpus==eg.get("corpus") and training.get("teacher_tokens",0)>=262144)
    accuracy=bool(same and audit(acc,name,"fast",1,50) and audit(acc,"hf_greedy","fast",1,50)
        and a.get("completed")==50 and a.get("regressions")==0 and a.get("accuracy") is not None
        and a.get("baseline_accuracy") is not None and a["accuracy"]>=a["baseline_accuracy"])
    ci=m.get("interval") or {};hf=m.get("hf_interval") or {}
    independent=bool(same and audit(gen,name,"confirmation",2,50) and audit(gen,"hf_greedy","confirmation",2,50)
        and audit(gen,"v27_strict","confirmation",2,50)
        and cg.get("tokens",0)>=128 and m.get("completed",0)>=100 and ci.get("clusters",0)>=10
        and hf.get("clusters",0)>=10 and m.get("guarded_accepted",0)>0 and m.get("regressions")==0
        and m.get("eligible_for_speedup_claim") and ci.get("low",0)>1 and hf.get("low",0)>1)
    return dict(seed=seed,checkpoint=h,matched=same,accuracy_pass=accuracy,independent_pass=independent,
        two_x=bool(accuracy and independent and min(ci.get("low",0),hf.get("low",0))>=2),
        speedup=m.get("speedup"),interval=ci,hf_interval=hf,accuracy=a.get("accuracy"),
        accepted=m.get("accepted"),guarded_accepted=m.get("guarded_accepted"),teacher_tokens=training.get("teacher_tokens"),
        corpus_sha256=corpus.get("local_corpus_sha256"),revision=ea.get("requested_revision"),
        resolved_revision=ea.get("model_revision"),policy={k:ca.get(k) for k in policy})

def multi_seed(rows,seeds):
    wanted=set(seeds);actual={r["seed"] for r in rows}
    hashes={r["checkpoint"] for r in rows if r["checkpoint"]}
    keys=("teacher_tokens","corpus_sha256","revision","resolved_revision","policy")
    complete=(len(wanted)>=3 and actual==wanted and len(rows)==len(wanted) and len(hashes)==len(wanted)
        and all(len({json.dumps(r.get(k),sort_keys=True) for r in rows})==1 for k in keys)
        and all(r.get("corpus_sha256") and r.get("teacher_tokens",0)>=262144 for r in rows))
    return dict(complete=complete,revision_pinned=bool(complete and rows[0]["revision"]),
        all_accuracy_pass=bool(complete and all(r["accuracy_pass"] for r in rows)),
        independent_speedup_confirmed=bool(complete and all(r["accuracy_pass"] and r["independent_pass"] for r in rows)),
        two_x_confirmed=bool(complete and all(r["two_x"] for r in rows)),seeds=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folders",nargs="*",type=Path);a=p.parse_args()
    folders=a.folders or sorted(x for x in Path("logs").glob("v27-*") if x.is_dir())[-1:]
    if not folders:raise SystemExit("No V27 results")
    for f in folders:
        print("\n==",f,"==")
        status=f/"status.json";manifest=f/"manifest.json"
        if status.is_file():
            d=json.loads(status.read_text());print("Running:",d["running"],"Queued:",d["queued"])
            print("Finished:",[(r["name"],r["status"]) for r in d["results"]])
        m=json.loads(manifest.read_text()) if manifest.is_file() else {}
        for file in sorted(f.glob("*.metrics.json")):
            d=json.loads(file.read_text());print(file.name,json.dumps(d["metrics"]))
        for file in sorted(f.glob("*.profile.json")):
            d=json.loads(file.read_text())
            print(file.name,"profile complete=",d.get("complete"),"admitted widths=",list(d.get("selected",{})))
            if d.get("complete") and not d.get("selected"):
                print("WARNING: no admitted batched width; sequential fallback cannot establish speculative acceleration.")
        for file in sorted(f.glob("*.json")):
            if file.name.endswith((".metrics.json",".profile.json")) or file.name in ("status.json","manifest.json"):continue
            d=json.loads(file.read_text())
            if "summary" not in d:continue
            print("\n",file.name)
            for name,r in d["summary"].items():
                print(f"{name:23s} {r['completed']}/{r['expected']} exact={r['all_exact']} "
                    f"speed={format(r.get('speedup',0),'.3f')+'x' if r['all_exact'] else 'INVALID/PARTIAL'} accepted={r.get('accepted')} guarded={r.get('guarded_accepted')} "
                    f"fallbacks={r.get('guard_fallbacks')} accuracy={r.get('accuracy')}")
            if m.get("stage")=="pilot" and file.name.endswith("-pilot.json"):
                label=file.name.split("-")[0]
                for cap in m["caps"]:
                    result=pilot_admission(d,label,m["dtype"],cap,1.,m.get("revisions",{}).get(label))
                    print(f"Pilot cap {cap} speed/correctness screen:",result or "not admitted")
        if m.get("stage")=="full":
            for label,model in m["models"].items():
                records=[]
                for seed in m["seeds"]:
                    stem=f"{label}-seed{seed}"
                    ap=f/(stem+"-fast.json");gp=f/(stem+"-confirmation.json")
                    if ap.is_file() and gp.is_file():
                        records.append(seed_result(json.loads(ap.read_text()),json.loads(gp.read_text()),model,m["dtype"],seed,m["caps"][0]))
                print(label,"full confirmation:",json.dumps(multi_seed(records,m["seeds"]),indent=2))
if __name__=="__main__":main()
