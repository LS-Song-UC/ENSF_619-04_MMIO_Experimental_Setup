"""Summarize trial records into tables, figures and a Markdown report.

    python analyze.py /content/drive/MyDrive/mmio_runs/formal
    python analyze.py runs/synthetic --out runs/synthetic/analysis
    python analyze.py /content/drive/MyDrive/mmio_runs --phase feasibility

Reads every trials.csv under the given root. Phases are never mixed: when the
root holds several phases, choose one with --phase. Anything other than formal
data is watermarked as not being results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mmio import analysis


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, help="default: <root>/analysis")
    ap.add_argument("--phase", choices=["formal", "feasibility", "smoke", "synthetic"])
    args = ap.parse_args()
    out = args.out or args.root / "analysis"
    res = analysis.run(args.root, out, args.phase)
    print(f"phase={res['phase']} {res['accounting']}")
    print(res["summary"][["condition_id", "input", "output", "n_valid", "mean_Wh", "sd_Wh"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
