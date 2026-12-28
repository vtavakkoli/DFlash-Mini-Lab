"""Summarize V26 scaling and require matched multi-seed independent evidence."""
import argparse
import json
from pathlib import Path
from experiments.qwen.qwen_v26_scale_oracle import audited_oracle,execution_policy


def audit_rows(data,minimum_repeats):
    rows=data.get("rows",[])
    by_prompt={}
    for r in rows:
        q=r.get("question");rep=r.get("repeat")
        if q is None or rep is None:return False
        reps=by_prompt.setdefault(q,set())
        if rep in reps:return False
        reps.add(rep)
        ref=r.get("baseline_ids")
        if ref is None or any(r.get(n+"_ids")!=ref or not r.get(n+"_exact") for n in ("baseline","optimized_greedy","v26_adaptive")):
            return False
    return len(by_prompt)==50 and all(len(reps)>=minimum_repeats for reps in by_prompt.values())

def seed_record(accuracy,comparison,model,dtype,seed):
    """Do not combine a different checkpoint, target, dtype, suite or seed."""
    ea=accuracy.get("environment",{});ec=comparison.get("environment",{})
    ca=accuracy.get("config",{});cc=comparison.get("config",{})
    a=accuracy.get("summary",{}).get("v26_adaptive",{})
    c=comparison.get("summary",{}).get("v26_adaptive",{})
    hash_=ea.get("checkpoint_sha256")
    same=bool(hash_ and hash_==ec.get("checkpoint_sha256")
        and all(e.get("target")==model and e.get("dtype")==dtype and e.get("training_seed")==seed for e in (ea,ec))
        and ea.get("model_revision")==ec.get("model_revision")
        and ea.get("requested_revision")==ec.get("requested_revision")
        and execution_policy(ca)==execution_policy(cc)
        and ca.get("suite")=="fast" and cc.get("suite")=="confirmation" and cc.get("source")=="latent")
    ci=c.get("paired_95pct_interval_vs_optimized_greedy") or {}
    controls=all(d.get("summary",{}).get(n,{}).get("all_exact",False)
        for d in (accuracy,comparison) for n in ("baseline","optimized_greedy"))
    accuracy_ok=bool(same and controls and audit_rows(accuracy,1) and a.get("completed")==a.get("expected")==50
        and a.get("all_exact") and a.get("regressions")==0 and a.get("accuracy") is not None
        and a.get("baseline_accuracy") is not None and a["accuracy"]>=a["baseline_accuracy"])
    confirmation_ok=bool(same and controls and audit_rows(comparison,2) and c.get("completed")==c.get("expected")
        and c.get("completed",0)>=100 and cc.get("repeats",0)>=2
        and c.get("all_exact") and c.get("accepted",0)>0 and ci.get("prompts",0)>=50
        and ci.get("clusters",0)>=10 and ci.get("low",0)>1 and c.get("regressions")==0
        and c.get("eligible_for_speedup_claim"))
    return dict(seed=seed,checkpoint=hash_,matched=same,accuracy_pass=accuracy_ok,
        independent_pass=confirmation_ok,confirmed=accuracy_ok and confirmation_ok,
        confirmed_2x=bool(accuracy_ok and confirmation_ok and ci.get("low",0)>=2),
        speedup=c.get("speedup_vs_optimized_greedy"),interval=ci,accuracy=a.get("accuracy"),
        accepted=c.get("accepted"),teacher_tokens=ea.get("training_config",{}).get("teacher_tokens"),
        corpus_sha256=ea.get("corpus",{}).get("local_corpus_sha256"),
        requested_revision=ea.get("requested_revision"),resolved_revision=ea.get("model_revision"),
        execution_policy=execution_policy(ca))


def multi_seed(records,expected_seeds):
    wanted=set(expected_seeds);actual={r["seed"] for r in records}
    hashes={r["checkpoint"] for r in records if r["checkpoint"]}
    corpora={r["corpus_sha256"] for r in records};budgets={r["teacher_tokens"] for r in records}
    revisions={(r.get("requested_revision"),r.get("resolved_revision")) for r in records}
    policies={json.dumps(r.get("execution_policy"),sort_keys=True) for r in records}
    complete=(len(wanted)>=3 and actual==wanted and len(records)==len(wanted)
        and len(hashes)==len(wanted) and len(corpora)==1 and None not in corpora
        and len(budgets)==1 and None not in budgets and len(revisions)==1 and len(policies)==1)
    return dict(complete=complete,revision_pinned=bool(len(revisions)==1 and next(iter(revisions))[0]),all_accuracy_pass=bool(complete and all(r["accuracy_pass"] for r in records)),
        independent_speedup_confirmed=bool(complete and all(r["confirmed"] for r in records)),
        two_x_confirmed=bool(complete and all(r["confirmed_2x"] for r in records)),
        speeds=[r["speedup"] for r in records],seeds=records)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folders",nargs="*",type=Path);a=p.parse_args()
    folders=a.folders or sorted(x for x in Path("logs").glob("v26-scale-*") if x.is_dir())[-1:]
    if not folders:raise SystemExit("No V26 scaling results")
    for folder in folders:
        print("\n==",folder,"==")
        status=folder/"status.json"
        if status.is_file():
            d=json.loads(status.read_text());print("Running:",d["running"],"Queued:",d["queued"])
            print("Finished:",[(r["name"],r["status"]) for r in d["results"]])
        manifest=folder/"manifest.json"
        m=json.loads(manifest.read_text()) if manifest.is_file() else {}
        for file in sorted(folder.glob("*-oracle.json")):
            d=json.loads(file.read_text())
            print("\n",file.name,d["environment"]["target"],d["environment"]["dtype"],"native greedy",d["environment"]["native_greedy"]["selected"])
            print("Execution policy:",execution_policy(d.get("config",{})))
            candidates=[]
            for name,r in d["summary"].items():
                if r.get("completed")!=r.get("expected") or not r.get("all_exact"):continue
                if name.startswith("oracle_") and r.get("controlled_fraction")==1. and not r.get("physical_delay_ms") and r.get("acceptance")==1. and audited_oracle(d,name):
                    candidates.append((r["speedup_vs_optimized_greedy"],name,r))
            if candidates:
                speed,name,row=max(candidates,key=lambda x:x[0])
                print(f"Best measured perfect oracle: {name} {speed:.3f}x, {row['tps']:.1f} tok/s (oracle only)")
                for dly in row.get("projected_delay_sensitivity",[]):
                    print(f"  add {dly['delay_ms']:g} ms/proposal -> projected {dly['speedup_vs_optimized_greedy']:.3f}x")
            else:print("No complete exact perfect oracle with matching greedy controls and token-level audit")
            if d.get("skipped"):print("Skipped:",d["skipped"])
        for file in sorted(folder.glob("*-compare.json")):
            d=json.loads(file.read_text());print("\n",file.name)
            if not all(d["summary"].get(n,{}).get("all_exact") for n in ("baseline","optimized_greedy")):
                print("WARNING: greedy control mismatch; all speed ratios are diagnostic/invalid for claims.")
            for name,r in d["summary"].items():
                print(f"{name:25s} {r['completed']}/{r['expected']} exact={r['all_exact']} "
                    f"speed={r.get('speedup_vs_optimized_greedy',0):.3f}x accepted={r.get('accepted')} CI={r.get('paired_95pct_interval_vs_optimized_greedy')}")
            if d.get("skipped"):print("Skipped:",d["skipped"])
        for file in sorted(folder.glob("*-accuracy.json")):
            d=json.loads(file.read_text());r=d.get("summary",{}).get("v26_adaptive",{})
            print(file.name,"exact=",r.get("all_exact"),"accuracy=",r.get("accuracy"),"baseline=",r.get("baseline_accuracy"),"completed=",r.get("completed"),"regressions=",r.get("regressions"))
        if m.get("stage") in ("confirm","smoke","retest"):
            for label,model in m["models"].items():
                records=[]
                for seed in m["seeds"]:
                    stem=f"{label}-seed{seed}"
                    ap=folder/(stem+"-accuracy.json");cp=folder/(stem+"-compare.json")
                    if ap.is_file() and cp.is_file():
                        records.append(seed_record(json.loads(ap.read_text()),json.loads(cp.read_text()),model,m["dtype"],seed))
                result=multi_seed(records,m["seeds"])
                print("\n",label,"multi-seed:",json.dumps(result,indent=2))

if __name__=="__main__":main()
