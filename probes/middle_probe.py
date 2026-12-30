"""Middle stage: given the stressed word as TEXT (as StresSLM would pass it) and the scene,
does Qwen name the right target and write a usable drawing instruction? No audio, no energy.

Styles:  dispute  "I never said she took the red scarf."   -> whom/what to turn to
         change   "Give the green box to the woman."       -> the corrected instruction
Inputs:  stress+photo (full), stress+description (text control), stress, photo, none
Prompts: plain, and with one worked example that uses unrelated objects.
Line 1 is scored by keyword; read the answers before trusting the totals.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from probes.theatre_items import SCENES  # noqa: E402
from probes.theatre_probe import BASE, Qwen, write  # noqa: E402

BALLS = "A man stands on the left and a woman stands on the right. Between them, a red ball and a blue ball sit on separate tables."
# (style, line, image, description, {stressed word: (must match, must not match)})
ITEMS = [
    ("dispute", SCENES["s1"]["line"], "s1_scarf.png", SCENES["s1"]["description"],
     {"she": (r"\bman\b", r"\bwoman\b"), "red": (r"\bblue\b", r"\bman\b|\bred\b")}),
    ("dispute", SCENES["s2"]["line"], "s2_box.png", SCENES["s2"]["description"],
     {"him": (r"\bwoman\b", r"\bman\b"), "green": (r"\byellow\b", r"\bgreen\b")}),
    ("change", "Give the green box to the woman.", "s2_box.png", SCENES["s2"]["description"],
     {"green": (r"yellow box to the woman", r"green"), "woman": (r"green box to the man\b", r"yellow")}),
    ("change", "Give the red ball to the man.", "s3_balls.png", BALLS,
     {"red": (r"blue ball to the man\b", r"\bred\b"), "man": (r"red ball to the woman", r"blue")}),
]
UNKNOWN = "If you don't know which word I stressed, or what the alternative is, write \"unknown\" instead of guessing."
RULES = {
    "dispute": ("The word I stress is the part I disagree with. The rest is true, but of a different person or thing. "
                "Find that alternative among the people and things around me.",
                ' For example, if I say "I never asked for the tall glass", stress "tall", and there is a tall glass and '
                'a short glass, the target is the short glass.',
                "TARGET: <the person or object that is the alternative>\n"
                "DRAW: <one sentence describing an actor on a stage facing that target, for an illustrator>"),
    "change": ("The word I stress is the part to change. Swap it for the alternative among the people and things "
               "around me, and keep the rest the same.",
               ' For example, if I say "Pass the small spoon to the chef", stress "small", and there is a small spoon and '
               'a large spoon, the corrected instruction is "Pass the large spoon to the chef."',
               "RESULT: <the corrected instruction>\n"
               "DRAW: <one sentence describing the scene after it is done, for an illustrator>"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True, help="model id or local snapshot folder")
    ap.add_argument("--out", type=Path, default=BASE / "middle_7b")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    q, rows = Qwen(a.qwen), []
    for style, line, image, desc, keys in ITEMS:
        img = Image.open(BASE / "scenes" / image).convert("RGB")
        rule, example, fmt = RULES[style]
        jobs = [(w, i) for w in keys for i in ("stress+photo", "stress+description", "stress")]
        jobs += [(None, "photo"), (None, "none")]
        for shot in ("plain", "example"):
            for word, inputs in jobs:
                text = f'My line is: "{line}"'
                if word:
                    text += f' {{"stressed_word": "{word}"}}'
                if inputs.endswith("description"):
                    text += f" Around me: {desc}"
                text += f"\n{rule}{example if shot == 'example' else ''}\n{UNKNOWN}\nReply with exactly two lines:\n{fmt}"
                ans = q.ask(text, image=img if inputs.endswith("photo") else None, max_new=90)[0]
                m = re.search(r"(?:TARGET|RESULT):\s*(.*?)(?=\s*DRAW:|\n|$)", ans)  # often all on one line
                first = (m.group(1) if m else ans.splitlines()[0] if ans else "").strip().lower()
                unknown = "unknown" in first
                if inputs in ("stress+photo", "stress+description"):
                    yes, no = keys[word]
                    ok, want = bool(re.search(yes, first)) and not re.search(no, first), yes
                else:  # the alternative cannot be known, so the right answer is "unknown"
                    ok, want = unknown, "unknown"
                rows.append(dict(style=style, prompt=shot, inputs=inputs, stressed=word or "", line=line,
                                 expected=want, correct=ok, answer=ans))
                print(f"{style:7} {shot:7} {inputs:18} {word or '-':6} {ok!s:5} {ans!r}", flush=True)
    write(a.out / "results.csv", rows)
    score = defaultdict(list)
    for r in rows:
        score[(r["style"], r["prompt"], r["inputs"])].append(r["correct"])
    print("\nSUMMARY")
    for k, v in sorted(score.items()):
        print(f"  {k[0]:8} {k[1]:8} {k[2]:19} {sum(v)}/{len(v)}")


if __name__ == "__main__":
    main()
