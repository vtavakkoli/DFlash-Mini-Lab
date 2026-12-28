"""Render a self-contained, no-network Pages site using audited CSVs."""
from pathlib import Path
import argparse
import csv
from html import escape
import shutil
from string import Template

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence/v27.2"

def read(name, folder=EV):
    with (folder / name).open(newline="") as f:
        return list(csv.DictReader(f))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    version = (ROOT / "VERSION").read_text().strip()
    rows = {(r["suite"], r["method"]):r for r in read("pilot_summary.csv")}
    partial = rows["oracle", "oracle_checkpoint_w32_p0.5"]
    full = rows["oracle", "oracle_full_w32_p0.5"]
    perfect = rows["oracle", "oracle_checkpoint_w32_p1"]
    legacy = { (r["suite"],r["method"]):r for r in read("audit_summary.csv", ROOT/"evidence/v27.1") }
    speed = lambda row: f'{float(row["speed_raw"]):.3f}'
    profile = read("pilot_profile.csv")
    assert all(r["exact"] == "True" for r in profile)
    suites = ["fast","confirmation","longform"]
    actual = ["baseline", "hf_greedy","v271_local","v271_latent","v271_hybrid","v271_hybrid_full","lookup_w8","lookup_w32","assistant_w8"]
    names = ["Raw greedy","HF greedy","Retrieval only","Learned only","Hybrid, checkpoint","Hybrid, full replay","Prompt lookup · w8","Prompt lookup · w32","Small assistant · w8"]
    table = []
    for key, name in zip(actual,names):
        klass = ' class="highlight"' if key == "v271_hybrid" else ' class="lookup-row"' if key.startswith("lookup") else ""
        table.append(f'<tr{klass}><th scope="row">{escape(name)}</th>'+''.join(f'<td>{speed(rows[s,key])}×</td>' if (s,key) in rows else '<td>—</td>' for s in suites)+'</tr>')
    charts=[]
    for suite, label, lookup in [("confirmation","Generation · 10 prompts","lookup_w8"),("longform","Long-form · 4 prompts","lookup_w32")]:
        chart=[]
        for key,name,klass in [("v271_hybrid","Hybrid","hybrid"),(lookup,"Prompt lookup","lookup")]:
            value=float(rows[suite,key]["speed_raw"])
            assert 0<=value<=1.4
            chart.append(f'<div class="chart-row"><span>{name}</span><div class="chart-track" aria-hidden="true"><div class="chart-bar {klass}" style="width:{100*value/1.4:.3f}%"></div></div><strong>{value:.3f}×</strong></div>')
        charts.append(f'<div class="chart-group"><h4>{label}</h4>{"".join(chart)}</div>')
    mapping = dict(version=version, partial_speed=speed(partial), perfect_speed=speed(perfect),full_speed=speed(full),
        calls_width=f'{100*int(partial["target_calls"])/int(full["target_calls"]):.4f}',
        replay_before=full["replay_tokens"],replay_after=partial["replay_tokens"],accepted=partial["accepted"],
        profile_count=f'{sum(int(r["transactions"]) for r in profile):,}',
        tokens=f'{sum(int(rows[s,"baseline"]["tokens"]) for s in suites):,}',
        accuracy=f'{100*float(rows["fast","baseline"]["accuracy"]):.0f}',
        legacy_speed=speed(legacy["legacy","v271_hybrid"]),
        actual_rows="".join(table), actual_chart="".join(charts))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"index.html").write_text(Template((ROOT/"site/index.html").read_text()).substitute(mapping))
    shutil.copyfile(ROOT/"site/styles.css",args.output/"styles.css")
    (args.output/".nojekyll").touch()
    data=args.output/"data"; data.mkdir(exist_ok=True)
    for name in ("pilot_summary.csv","pilot_profile.csv","pilot_comparisons.csv","pilot_sources.csv","pilot_audit_inputs.zip"):
        shutil.copyfile(EV/name, data/name)
    print(f"Built research dashboard v{version} in {args.output}")

if __name__=="__main__":
    main()
