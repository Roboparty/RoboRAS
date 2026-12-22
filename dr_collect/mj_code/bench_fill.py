"""Provide timing-only private copies of physics-accepted training cases (no eval leakage)."""
import json,shutil
from pathlib import Path
from spec_physics import ROOT,dump
out=ROOT/"bench/inputs/attempts"
formal=ROOT/"spec_G5/attempts"
n=0
for p in sorted(formal.glob("clean-*/outcome.json")):
    row=json.loads(p.read_text())
    if not row["passed"]:continue
    case=Path(row["case"]); copy=case.parent/"benchmark-copy"
    if not copy.exists():shutil.copytree(case,copy)
    dest=out/("zzbench-"+case.parent.name)
    dest.mkdir(exist_ok=True)
    dump(dest/"outcome.json",dict(row,case=str(copy),benchmark_only=True,origin=str(case)))
    n+=1
    if n>=12:break
print("benchmark private copies:",n)
