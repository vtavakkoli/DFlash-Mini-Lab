"""Summarize partial and completed V26 checkpoints, profiling and benchmarks."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folders",nargs="*",type=Path);a=p.parse_args()
    folders=a.folders or sorted((x for x in Path("logs").glob("v26-*") if x.is_dir()),key=lambda x:x.stat().st_mtime)[-1:]
    if not folders:raise SystemExit("No V26 run directories")
    fast={};confirmation=[]
    for folder in folders:
        print("\n==",folder,"==")
        status=folder/"status.json"
        if status.is_file():
            d=json.loads(status.read_text());print("Running:",d["running"],"Queued:",d["queued"])
            print("Finished:",[(r["name"],r["status"]) for r in d["results"]])
        for path in sorted(folder.glob("*.metrics.json")):
            d=json.loads(path.read_text());print("Teacher:",d["splits"],"Packed:",d.get("packed_preflight"))
            for k,m in d["validation"].items():
                print(f"{k:16s} prefix={m['mean_accepted_prefix']:.4f} agreement={m['token_agreement']:.2%} "
                      f"latency={m['proposal_latency']['median_ms']:.3f}ms gate={m.get('gate',{}).get('brier')}")
        for path in sorted(folder.glob("*.cuda.json")):
            d=json.loads(path.read_text());print(path.name,"backend=",d["selected_backend"],"widths=",d["selected_widths"])
        for path in sorted(folder.glob("*.checkpoint.json")):
            d=json.loads(path.read_text());print(path.name,"checkpoint widths=",d["widths"],"reason=",d["reason"])
        for path in sorted(folder.glob("*.json")):
            if path.name.endswith((".cuda.json",".profile.json",".metrics.json",".cuda-trace.json",".checkpoint.json")) or path.name=="status.json":continue
            d=json.loads(path.read_text())
            if "summary" not in d:continue
            print("\n",path.name)
            for k,m in d["summary"].items():
                print(f"{k:20s} {m['completed']}/{m['expected']} speed={m['speedup_vs_optimized_greedy']:.3f}x "
                      f"exact={m['all_exact']} direct={m['direct_accepted']}/{m['direct_proposed']} "
                      f"checkpoint={m['checkpoint_commits']} replay_avoided={m['replay_tokens_avoided']} "
                      f"bypass={m['context_gate_skips']} graph/fused={m['proposal_backend_calls']} acc={m['accuracy']} "
                      f"regressions={m['regressions']}")
                if m.get("phase_seconds"):
                    phases=m["phase_seconds"];total=sum(phases.values())
                    print("  phase ms/token:", " ".join(f"{n}={1000*v/max(1,m['tps']*total):.3f}" for n,v in phases.items() if v>0))
            primary=d["summary"].get("v26_adaptive",{});key=d["environment"].get("checkpoint_sha256")
            if not key or not primary:continue
            if d["config"]["suite"]=="fast":
                fast[key]=bool(primary["completed"]==primary["expected"]==50 and primary["all_exact"]
                    and primary["regressions"]==0 and primary["accuracy"]>=primary["baseline_accuracy"])
            if d["config"]["suite"]=="confirmation":confirmation.append((path,key,primary))
    for path,key,m in confirmation:
        accuracy=fast.get(key,False)
        print(f"Confirmation {path}: matched FastEval-50 pass={accuracy}; "
              f"independent speed pass={m['independent_confirmation_pass']}; "
              f"2x confirmed={accuracy and m['eligible_for_2x_confirmation']}")

if __name__=="__main__":main()
