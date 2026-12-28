"""Reaudit V27.2 pilot raw output IDs, EOS, observed accuracy, timings and profiles.

Usage: python3 audit_pilot.py PILOT.zip --out analysis
The input archive is private; only nonidentifying aggregates are exported.
"""
import argparse
import collections
import csv
import json
import math
import random
import zipfile
from pathlib import Path


def load(z, suffix):
    names = [name for name in z.namelist() if name.endswith("/" + suffix)]
    assert len(names) == 1, names
    return json.loads(z.read(names[0]))


def interval(rows, method, baseline, draws=1000):
    groups = {}
    for r in rows:
        key = r.get("confirmation_topic", r["question"])
        pair = groups.setdefault(key, [0., 0.])
        pair[0] += r[baseline]["seconds"]
        pair[1] += r[method]["seconds"]
    pairs = list(groups.values())
    rng = random.Random(2405)
    vals = []
    for _ in range(draws):
        sample = rng.choices(pairs, k=len(pairs))
        vals.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
    vals.sort()
    return vals[int(.025*draws)], vals[int(.975*draws)], len(pairs)


def write_csv(out, name, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records, sources, comparisons, profiles = [], [], [], []
    actual_tokens = actual_prompts = audited_pairs = 0
    with zipfile.ZipFile(args.archive) as z:
        env = load(z, "environment.json")
        eos = set(env["eos_ids"])
        suites = {}
        for suite in ("oracle", "fast", "confirmation", "longform"):
            d = load(z, suite + ".json")
            suites[suite] = d
            assert d["environment"] == env and d["eos_aware"]
            rows = d["rows"]
            assert len(rows) == d["expected"]
            assert len({(r["question"], r["repeat"]) for r in rows}) == len(rows)
            raw = sum(r["baseline"]["seconds"] for r in rows)
            hf = sum(r["hf_greedy"]["seconds"] for r in rows)
            tokens = sum(len(r["reference_ids"]) for r in rows)
            eos_count = 0
            for r in rows:
                ids = r["reference_ids"]
                assert 0 < len(ids) <= d["token_limit"]
                assert not any(t in eos for t in ids[:-1])
                assert ids[-1] in eos or len(ids) == d["token_limit"]
                assert r["baseline_ids"] == ids == r["hf_greedy_ids"]
                assert r["repetition"]["eos_terminated"] == (ids[-1] in eos)
                eos_count += ids[-1] in eos
            if suite != "oracle":
                actual_tokens += tokens
                actual_prompts += len(rows)
            for name, summary in d["summary"].items():
                if name in d["unavailable"]:
                    assert summary["completed"] == 0
                    continue
                assert summary["completed"] == len(rows)
                for r in rows:
                    m = r[name]
                    assert r[name+"_exact"] and r[name+"_ids"] == r["reference_ids"]
                    assert m["tokens"] == len(r["reference_ids"])
                    assert m["seconds"] > 0 and math.isfinite(m["seconds"])
                    if suite == "fast":
                        assert r[name+"_correct"] == r["baseline_correct"]
                    audited_pairs += 1
                seconds = sum(r[name]["seconds"] for r in rows)
                accepted = sum(r[name].get("accepted") or 0 for r in rows)
                proposed = sum(r[name].get("proposed") or 0 for r in rows)
                assert accepted == summary["accepted"] and proposed == summary["proposed"]
                assert math.isclose(raw/seconds, summary["speedup"], rel_tol=1e-10)
                records.append(dict(suite=suite,method=name,requests=len(rows),
                    eos_terminated=eos_count,tokens=tokens,seconds=seconds,
                    tps=tokens/seconds,speed_raw=raw/seconds,speed_hf=hf/seconds,
                    accepted=accepted,proposed=proposed,target_calls=summary.get("target_calls"),
                    replay_tokens=summary.get("replay_tokens"),checkpoint_commits=summary.get("checkpoint_commits"),
                    replay_tokens_avoided=summary.get("replay_tokens_avoided"),
                    accuracy=summary.get("accuracy"),regressions=summary.get("regressions")))
                for source in summary.get("sources", {}):
                    count = collections.Counter()
                    for r in rows:
                        count.update(r[name].get("sources", {}).get(source, {}))
                    for key in ("accepted","proposed","checkpoint_commits","replay_tokens_avoided"):
                        assert count[key] == summary["sources"][source].get(key,0)
                    sources.append(dict(suite=suite,method=name,source=source,
                        **{k:count[k] for k in ("accepted","proposed","blocks","queries","gate_skips",
                        "checkpoint_commits","replay_tokens","replay_tokens_avoided","draft_seconds",
                        "snapshot_seconds","verify_seconds","replay_seconds","checkpoint_seconds","seconds")}))
                if suite != "oracle" and name != "v271_hybrid":
                    low,high,clusters=interval(rows,"v271_hybrid",name)
                    ratio=seconds/sum(r["v271_hybrid"]["seconds"] for r in rows)
                    saved=d["comparison"][name]
                    assert math.isclose(ratio,saved["speedup"],rel_tol=1e-10)
                    assert math.isclose(low,saved["interval"]["low"],rel_tol=1e-10)
                    assert math.isclose(high,saved["interval"]["high"],rel_tol=1e-10)
                    comparisons.append(dict(suite=suite,baseline=name,hybrid_speedup=ratio,
                        ci_low=low,ci_high=high,clusters=clusters))
        p = load(z, "verification.profile.json")
        assert p["complete"]
        for key in ("rows","checkpoint_rows"):
            count = collections.Counter((r["context"],r["width"],bool(r["exact"])) for r in p[key])
            for (context,width,exact),n in sorted(count.items()):
                profiles.append(dict(route=key,context=context,width=width,exact=exact,transactions=n))
        assert all(r["exact"] for r in p["rows"]+p["checkpoint_rows"])
        for width in p["checkpoint_widths"]:
            for context in (64,512,2048):
                selected=[r for r in p["checkpoint_rows"] if r["width"]==width and r["context"]==context]
                seeds={r["seed"] for r in selected}
                assert len(seeds)==2
                assert {(r["seed"],r["accepted"]) for r in selected}=={(s,j) for s in seeds for j in range(width)}
                assert len(selected)==2*width
        print("Audited",audited_pairs,"supported method/request pairs;",actual_tokens,
              "actual reference tokens;",actual_prompts,"actual prompts;",
              len(p["rows"]), "full and",len(p["checkpoint_rows"]),"checkpoint profile rows.")
    for name, rows in (("pilot_summary.csv",records),("pilot_sources.csv",sources),
                       ("pilot_comparisons.csv",comparisons),("pilot_profile.csv",profiles)):
        write_csv(args.out,name,rows)


if __name__ == "__main__":
    main()
