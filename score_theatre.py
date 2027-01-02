"""Blind scoring of a theatre run (rules: SCORING.md).

    python score_theatre.py prepare runs/theatre_formal           build the scoring page
    python score_theatre.py judge runs/theatre_formal             ask GPT Astra 6.3 (needs OPENAI_API_KEY)
    python score_theatre.py merge runs/theatre_formal --scores ~/Downloads/scores_xxxx.json

Everything goes into <run>/scoring/. Do not open key.json, judge.jsonl or the run's report before you have finished scoring.
"""
import argparse
from pathlib import Path

from theatre import scoring

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("step", choices=["prepare", "judge", "merge"])
ap.add_argument("run_dir", type=Path)
ap.add_argument("--phase", default="formal", choices=["formal", "feasibility", "smoke"])
ap.add_argument("--scores", type=Path, help="merge: the file saved by the scoring page")
a = ap.parse_args()
out = a.run_dir / "scoring"
if a.step == "prepare":
    n = scoring.prepare(a.run_dir, a.phase, out)
    print(f"{n['text']} answers, {n['speech']} voice clips, {n['image']} pictures\nopen in Chrome: {out / 'index.html'}")
elif a.step == "judge":
    print(scoring.judge(out), "answers judged; saved in", out / "judge.jsonl")
else:
    if not a.scores:
        ap.error("merge needs --scores")
    print(scoring.merge(out, a.scores).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("report:", out / "report.md")
