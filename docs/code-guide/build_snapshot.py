"""Refresh the offline guide's source snapshot; no third-party dependencies.

Run from any directory: python3 docs/code-guide/build_snapshot.py
The narrative is curated separately and must be reviewed after source changes.
"""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SITE = Path(__file__).resolve().parent / "site"
paths = sorted((ROOT / "src" / "g1_wbc").rglob("*.py"))
paths += sorted((ROOT / "tests").glob("*.py"))
paths += sorted((ROOT / "scripts").glob("*.sh"))
paths += [ROOT / "README.md", ROOT / "pyproject.toml"]
sources = {str(p.relative_to(ROOT)): p.read_text() for p in paths}
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
data = {
    "commit": commit,
    "narrativeCommit": "de44423d333cf0013e688df3786ffacc90cee3f4",
    "sources": sources,
    "metrics": json.loads((ROOT / "results/pico_stand_causal.json").read_text()),
}
SITE.mkdir(parents=True, exist_ok=True)
(SITE / "snapshot.js").write_text("window.GUIDE_SNAPSHOT = " + json.dumps(data, ensure_ascii=False) + ";\n")
print(f"Wrote {len(sources)} source files to {SITE / 'snapshot.js'}")
