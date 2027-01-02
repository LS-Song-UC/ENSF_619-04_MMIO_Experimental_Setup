"""Summarize theatre-task runs: python analyze_theatre.py runs/theatre_feasibility [--phase X] [--out DIR]"""
import argparse
from pathlib import Path

from theatre import analysis

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("root", type=Path)
ap.add_argument("--phase", choices=["formal", "feasibility", "smoke"])
ap.add_argument("--out", type=Path, help="default: <root>/analysis")
a = ap.parse_args()
out = a.out or a.root / "analysis"
s = analysis.run(a.root, out, a.phase)
print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("report:", out / "report.md")
