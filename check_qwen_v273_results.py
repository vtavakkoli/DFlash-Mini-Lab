"""Read V27.3 partial and complete results without loading a model."""
import json
import sys
from pathlib import Path
from collections import defaultdict

def main():
    for arg in sys.argv[1:]:
        root=Path(arg)
        print("\n==",root,"==")
        if (root/"status.json").exists():
            d=json.loads((root/"status.json").read_text())
            print("Running:",d["running"],"Queued:",d["queued"])
            print("Finished:",[(r["name"],r["status"]) for r in d["results"]])
        for path in sorted(root.glob("**/environment.json")):
            d=json.loads(path.read_text())
            print(path.parent.name,"admitted full",d["full_widths"],"checkpoint",d["checkpoint_widths"],"unsupported",d["skipped"])
        campaigns=defaultdict(list)
        for path in sorted(root.glob("**/*.json")):
            if path.name not in ("fast.json","confirmation.json","longform.json"):continue
            d=json.loads(path.read_text());s=d["summary"];e=d["environment"]
            campaigns[(e["model"],e["dtype"],e.get("revision"),d["suite"])].append(d)
            print(path.parent.name,path.name,len(d["rows"]),"/",d["expected"])
            for name,m in s["methods"].items():
                speed=m["speed_vs_greedy"].get("speedup")
                print(f" {name:22s} exact={m['all_exact']} speed={f'{speed:.3f}x' if speed else 'INVALID/PARTIAL'} "
                      f"accepted={m['accepted']} record={m['peak_record_bytes']/1024**2:.1f}MiB")
            for name,m in s["matched_recovery"].items():
                print(" ",name,f"{m['speedup']:.3f}x" if m["comparable"] else "INVALID/PARTIAL",
                      "CI=",m.get("interval"),"passes=",m.get("recovery_gain_screen"))
        for (model,dtype,revision,suite),runs in campaigns.items():
            if len(runs)<2:continue
            print("Across evaluation-order seeds",model,dtype,suite,"revision",revision)
            seeds={r["environment"]["seed"] for r in runs}
            for key in runs[0]["summary"]["matched_recovery"]:
                pairs=[r["summary"]["matched_recovery"].get(key,{}) for r in runs]
                speeds=[x.get("speedup") for x in pairs]
                scope={"fast":50,"confirmation":50,"longform":20}[suite]
                full=all(r["environment"]["stage"]=="confirm" and r["environment"]["repeats"]>=2
                         and len(r["rows"])==r["expected"]==scope*r["environment"]["repeats"]
                         and len({x["prompt_id"] for x in r["rows"]})==scope for r in runs)
                # Repeated prompt corpus: do not treat different order seeds
                # as independent prompts or inflate bootstrap sample counts.
                consistent=bool(full and len(seeds)>=3 and len(seeds)==len(runs) and revision
                                and all(x.get("recovery_gain_screen") for x in pairs))
                print(" ",key,"seeds",sorted(seeds),"speeds",speeds,
                      "all full runs pass recovery screen:",consistent)
if __name__=="__main__":main()
