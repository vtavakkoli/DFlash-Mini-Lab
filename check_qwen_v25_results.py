"""Summarize partial and completed V25 JSON reports; no PyTorch needed."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="*",type=Path)
    a=p.parse_args()
    folders=a.folders or sorted(Path("logs").glob("v25-*"),key=lambda x:x.stat().st_mtime)[-1:]
    if not folders:raise SystemExit("No V25 run directories found")
    fast={};confirmation=[]
    for folder in folders:
        print("\n==",folder,"==")
        status=folder/"status.json"
        if status.is_file():
            d=json.loads(status.read_text())
            print("Running:",d["running"],"Queued:",d["queued"])
            print("Finished:",[(r["name"],r["status"]) for r in d["results"]])
        for path in sorted(folder.glob("*.metrics.json")):
            d=json.loads(path.read_text())
            print("Teacher:",d["splits"],"Packed:",d.get("packed_preflight"))
            for k,m in d["validation"].items():
                print(f"{k:16s} prefix={m['mean_accepted_prefix']:.4f} "
                      f"agreement={m['token_agreement']:.2%} latency={m['proposal_latency']['median_ms']:.3f}ms")
        for path in sorted(folder.glob("*.cuda.json")):
            d=json.loads(path.read_text())
            print(path.name,"backend=",d["selected_backend"],"widths=",d["selected_widths"])
        for path in sorted(folder.glob("*.json")):
            if path.name.endswith((".cuda.json",".profile.json",".metrics.json",".cuda-trace.json")) or path.name=="status.json":
                continue
            d=json.loads(path.read_text())
            if "summary" not in d:continue
            print("\n",path.name)
            for k,m in d["summary"].items():
                print(f"{k:17s} {m['completed']}/{m['expected']} speed={m['speedup_vs_optimized_greedy']:.3f}x "
                      f"exact={m['all_exact']} direct={m['direct_accepted']}/{m['direct_proposed']} "
                      f"kernel_calls={m['recurrent_kernel_calls']} acc={m['accuracy']} "
                      f"regressions={m['regressions']}")
            primary=d["summary"].get("v25_causal",{})
            key=d["environment"].get("checkpoint_sha256")
            if not key:continue
            if d["config"]["suite"]=="fast" and key and primary:
                fast[key]=bool(primary["completed"]==primary["expected"]==50 and primary["all_exact"]
                    and primary["regressions"]==0 and primary["accuracy"]>=primary["baseline_accuracy"])
            if d["config"]["suite"]=="confirmation" and primary:
                confirmation.append((path,key,primary))
    for path,key,m in confirmation:
        accuracy=fast.get(key,False)
        print(f"Confirmation {path}: matched FastEval-50 pass={accuracy}; "
              f"independent speed pass={m['independent_confirmation_pass']}; "
              f"2x confirmed={accuracy and m['eligible_for_2x_confirmation']}")

if __name__=="__main__":main()
