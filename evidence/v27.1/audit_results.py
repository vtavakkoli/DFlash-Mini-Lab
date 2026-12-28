"""Reaudit an archived principal FP32 screen; regenerate tables/figure data.

Usage: python3 audit_results.py /path/to/FP32-screen.zip
This script has no dependencies outside the standard library. The original
raw archive is kept separate from the anonymous submission project.
"""
from pathlib import Path
import argparse
import collections
import csv
import json
import math
import zipfile

METHODS = {"baseline":"Raw greedy", "hf_greedy":"HF greedy",
           "v271_local":"Retrieval only", "v271_latent":"Learned only",
           "v271_hybrid_full":"Hybrid, no CP", "v271_hybrid":"Hybrid, CP"}

def load(archive, name):
    with zipfile.ZipFile(archive) as z:
        matches = [p for p in z.namelist() if p.endswith("/float32/" + name + ".json")]
        if len(matches) != 1:
            raise ValueError(f"Expected one FP32 {name}.json, got {matches}")
        return json.loads(z.read(matches[0]))

def audit(d):
    rows = d["rows"]
    assert len(rows) == d["expected"]
    for row in rows:
        gt = row["reference_ids"]
        assert gt and row["baseline_ids"] == gt == row["hf_greedy_ids"]
        for name in d["summary"]:
            m = row[name]
            assert m["seconds"] > 0 and math.isfinite(m["seconds"])
            assert row[name + "_exact"] and row[name + "_ids"] == gt
            assert m["tokens"] == len(gt)
            if d["suite"] == "fast" and row.get("baseline_correct") is not None:
                assert row[name + "_correct"] == row["baseline_correct"]
    for name in d["summary"]:
        sec = sum(row[name]["seconds"] for row in rows)
        tok = sum(row[name]["tokens"] for row in rows)
        raw = sum(row["baseline"]["seconds"] for row in rows)
        hf = sum(row["hf_greedy"]["seconds"] for row in rows)
        yield dict(suite=d["suite"], method=name, cases=len(rows), tokens=tok,
                   tps=tok/sec, speed_raw=raw/sec, speed_hf=hf/sec,
                   accepted=sum(r[name].get("accepted",0) or 0 for r in rows),
                   proposed=sum(r[name].get("proposed",0) or 0 for r in rows))

def repetition(ids):
    grams = [tuple(ids[i:i+8]) for i in range(len(ids)-7)]
    if not grams:return 0.
    return 1-len(set(grams))/len(grams)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("--out",type=Path,default=Path("."))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    records=[];points=[]
    for suite in ("oracle","legacy","pilot","fast"):
        d=load(a.archive,suite)
        records.extend(audit(d))
        if suite in ("legacy","pilot"):
            for i,r in enumerate(d["rows"],1):
                points.append(dict(suite=suite, prompt=i, repetition=repetition(r["reference_ids"]),
                    speed_raw=r["baseline"]["seconds"]/r["v271_hybrid"]["seconds"],
                    speed_hf=r["hf_greedy"]["seconds"]/r["v271_hybrid"]["seconds"]))
    for label,rows in [("audit_summary",records),("repetition_points",points)]:
        with (a.out/(label+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f"Audited {sum(x['cases'] for x in records)} method/request pairs; all token sequences identical.")
    for suite in ("legacy","pilot"):
        for r in records:
            if r["suite"]==suite and r["method"]=="v271_hybrid":
                print(r)
if __name__=="__main__":main()
