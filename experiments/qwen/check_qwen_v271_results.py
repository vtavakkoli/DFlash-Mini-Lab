"""Read V27.1 progress, numerical diagnostics, and independent claim gate."""
import json
import sys
from pathlib import Path


def read(path):
    if not path.is_file():return {}
    return json.loads(path.read_text())


def claim(fast,confirmation,name):
    """Require the same target, predictor, execution and retrieval run, and raw
    exactness on both suites. Independently recheck saved row coverage."""
    fm=fast.get("summary",{}).get(name,{})
    cm=confirmation.get("summary",{}).get(name,{})
    env=fast.get("environment",{})
    if not env or env!=confirmation.get("environment",{}) or not env.get("checkpoint_sha256"):return False,False
    def audit(data,n,suite):
        rows=data.get("rows",[])
        if data.get("suite")!=suite or data.get("expected")!=n or len(rows)!=n:return False
        # The runner has a frozen suite; recheck every expected question/repeat.
        if suite=="confirmation":
            from experiments.qwen.qwen_v27_train import evaluation_cases
            tasks=evaluation_cases("confirmation")
        else:
            from experiments.qwen.run_qwen_v16 import cases
            tasks=cases()
        repeats=n//len(tasks)
        expected={(q,r) for _,q,_ in tasks for r in range(repeats)}
        if {(r.get("question"),r.get("repeat")) for r in rows}!=expected:return False
        return all(r.get("reference_ids") and all(r.get(m+"_exact") and r.get(m+"_ids")==r["reference_ids"]
                   for m in ("baseline","hf_greedy",name)) for r in rows)
    if confirmation.get("config",{}).get("stage")!="confirm":return False,False
    n=confirmation.get("expected",0)
    if n<100 or n%50 or not audit(fast,50,"fast") or not audit(confirmation,n,"confirmation"):return False,False
    if not (fm.get("all_exact") and fm.get("completed")==50 and fm.get("accuracy")==fm.get("baseline_accuracy")
            and fm.get("accuracy") is not None and fm.get("regressions")==0 and cm.get("independent_speed_screen")):return False,False
    from experiments.qwen.run_qwen_v271 import summarize
    actual=summarize(confirmation["rows"],[name],n,"confirmation")[name]
    return bool(actual.get("independent_speed_screen")),bool(actual.get("two_x_speed_screen"))


def main(paths):
    for folder in map(Path,paths):
        print("\n==",folder,"==")
        status=read(folder/"status.json")
        if status:
            print("Running:",status.get("running"),"Queued:",status.get("queued"))
            print("Finished:",[(r["name"],r["status"]) for r in status.get("results",[])])
        workers=[folder] if (folder/"verification.profile.json").exists() else [p for p in (folder/"bfloat16",folder/"float32") if p.is_dir()]
        for worker in workers:
            print("\n",worker.name)
            prof=read(worker/"verification.profile.json")
            if prof:
                failed=sum(not x.get("exact") for x in prof["rows"])
                print("Profile complete:",prof.get("complete"),"rows:",len(prof["rows"]),"failed:",failed,
                      "full widths:",list(prof.get("selected",{})),"checkpoint widths:",prof.get("checkpoint_widths",[]))
                for backend in ("original","triton"):
                    rows=[r for r in prof["rows"] if r["backend"]==backend]
                    if rows:
                        mismatch=sum(len(r.get("numerical",{}).get("argmax_mismatch_positions",[])) for r in rows)
                        finite=[r["numerical"]["max_abs_error"] for r in rows if r.get("numerical",{}).get("finite")]
                        print(f"  {backend}: exact={sum(r['exact'] for r in rows)}/{len(rows)} argmax mismatches={mismatch} max error={max(finite,default=0):.5g}")
                for w,m in prof.get("selected",{}).items():
                    print(f"  w{w}: {m['backend']} perfect p90={1000*m['perfect_p90_seconds']:.2f}ms max-logit-error={m['max_logit_error']:.5g}")
            for suite in ("oracle","legacy","pilot","fast","confirmation"):
                d=read(worker/(suite+".json"))
                if not d:continue
                print("\n",suite)
                if d.get("environment",{}).get("dtype_transfer"):print("  BF16-trained predictor transferred to FP32 (no precision-matched retraining)")
                for name,m in d["summary"].items():
                    print(f"{name:28} {m['completed']}/{m['expected']} exact={m['all_exact']} "
                          f"speed={m.get('speedup',0):.3f}x tps={m.get('tps',0):.2f} "
                          f"accepted={m.get('accepted',0)} screened={m.get('screened_commits',0)} "
                          f"checkpoint={m.get('checkpoint_commits',0)} replay={m.get('replay_tokens',0)} "
                          f"failure={m.get('backend_failures',0)+m.get('numerical_mismatches',0)} acc={m.get('accuracy')}")
                    if m.get("sources"):print("  source accepted:",{k:v.get("accepted",0) for k,v in m["sources"].items()})
            fast=read(worker/"fast.json");conf=read(worker/"confirmation.json")
            if conf:
                for name in ("v271_local","v271_latent","v271_hybrid"):
                    passed,two=claim(fast,conf,name)
                    print(name,"independent speed+accuracy gate:",passed,"2x:",two,
                          "(single checkpoint seed; not multi-seed publication confirmation)")

if __name__=="__main__":
    if len(sys.argv)<2:raise SystemExit("usage: check_qwen_v271_results.py RUN [RUN ...]")
    main(sys.argv[1:])
