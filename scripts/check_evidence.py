"""Verify frozen evidence and version consistency without PyTorch or network access."""
from pathlib import Path
import json
import re
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
version = (ROOT / "VERSION").read_text().strip()
assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version), version
assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == version
assert f'__version__ = "{version}"' in (ROOT / "src/dflash_mini_lab/__init__.py").read_text()
assert re.search(rf"(?m)^version: {re.escape(version)}$", (ROOT / "CITATION.cff").read_text())
assert json.loads((ROOT / ".zenodo.json").read_text())["version"] == version
assert f"## {version} " in (ROOT / "CHANGELOG.md").read_text()
assert f"--branch v{version}" in (ROOT / "README.md").read_text()

for folder, script, archive, tables in [
    ("v27.2", "audit_pilot.py", "pilot_audit_inputs.zip", ["pilot_summary.csv", "pilot_comparisons.csv", "pilot_sources.csv", "pilot_profile.csv"]),
    ("v27.1", "audit_results.py", "legacy_audit_inputs.zip", ["audit_summary.csv", "repetition_points.csv"]),
]:
    src = ROOT / "evidence" / folder
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(src / script), str(src / archive), "--out", tmp], check=True)
        for table in tables:
            assert (Path(tmp) / table).read_bytes() == (src / table).read_bytes(), f"Evidence drift: {folder}/{table}"
print(f"Verified release v{version}: version metadata and all six evidence tables.")
