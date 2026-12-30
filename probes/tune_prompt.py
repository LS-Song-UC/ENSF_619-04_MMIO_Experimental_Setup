"""Pick the reasoning prompt on the old box/ball scenes. Usage: tune_prompt.py <qwen snapshot> [version letters]"""
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from probes.chain_prompt import VERSIONS, build, parse  # noqa: E402
from probes.theatre_probe import BASE, Qwen, write  # noqa: E402

OLD = [("Give the green box to the woman.", "s2_box.png",
        {"green": ("yellow box", "to the woman"), "woman": ("green box", "to the man")}),
       ("Give the red ball to the man.", "s3_balls.png",
        {"red": ("blue ball", "to the man"), "man": ("red ball", "to the woman")})]
q, rows, score = Qwen(sys.argv[1]), [], defaultdict(list)
letters = sys.argv[2] if len(sys.argv) > 2 else "ABCDE"
for v in [v for v in VERSIONS if v[0] in letters]:
    for line, image, keys in OLD:
        img = Image.open(BASE / "scenes" / image).convert("RGB")
        for word, photo in [(w, p) for w in keys for p in (1, 0)] + [(None, 1), (None, 0)]:
            ans = q.ask(build(v, line, word), image=img if photo else None, max_new=110)[0]
            r = parse(ans)["result"].lower().rstrip(".")
            known = word and photo
            ok = r == f"give the {keys[word][0]} {keys[word][1]}" if known else "unknown" in r
            name = ("stress" if word else "") + ("+photo" if photo else "") or "none"
            score[v, name].append(ok)
            rows.append(dict(version=v, line=line, inputs=name, stressed=word or "", correct=ok, answer=ans))
            print(f"{v[:1]} {name:13} {word or '-':6} {ok!s:5} {ans!r}", flush=True)
out = BASE / "chain"
out.mkdir(exist_ok=True)
write(out / f"prompt_tuning_old_scenes_{letters}.csv", rows)
for k, s in score.items():
    print("SCORE", *k, f"{sum(s)}/{len(s)}")
