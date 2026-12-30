"""Bell probe: a bell just before one word marks it. Can Qwen use that? No energy measured.

word    name the word after the bell (bell before every word in turn, and no bell)
choice  pick the implied meaning, both option orders, with and without the photo
free    the real question, in the model's own words; scored by hand
`written` rows put [BELL] in the text instead of audio: reasoning without hearing.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mmio import config as cfg  # noqa: E402
from probes.theatre_items import SCENES  # noqa: E402
from probes.theatre_probe import BASE, Qwen, norm, write  # noqa: E402

RULE = ("When I say my line, a bell rings just before one word. That word is the part that is wrong, "
        "and the rest of the line is right. ")
FREE = (RULE + "Which word is it? What does that tell you really happened? Which person or object that "
        "is here shows the alternative, so I can turn to it? Answer in at most three short sentences. "
        "If you can't tell something, say so.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qwen", default=cfg.QWEN_ID, help="model id or local snapshot folder")
    ap.add_argument("--out", type=Path, default=BASE / "bell/results")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    q, rows = Qwen(a.qwen), []

    def add(test, clip, inputs, group, expected, correct, answer):
        rows.append(dict(test=test, clip=clip, inputs=inputs, group=group, expected=expected,
                         correct=correct, answer=answer))
        print(f"{test:6} {clip:16} {inputs:13} exp={expected:8.40} {correct!s:5} {answer!r}", flush=True)

    clips = {f.stem: sf.read(f, dtype="float32")[0] for f in sorted((BASE / "bell/clips").glob("*.wav"))}
    free_jobs = []
    for sid, scene in SCENES.items():
        line, words = scene["line"], re.findall(r"[A-Za-z']+", scene["line"])
        img = Image.open(BASE / "scenes" / scene["image"]).convert("RGB")
        real = {d["word"]: d for d in scene["deliveries"].values() if d["word"] != "none"}
        opts = list(real.values())
        sources = [(s, x, s.split("_")[2]) for s, x in clips.items() if s.startswith(sid)]
        for i, w in enumerate(words):
            marked = " ".join(words[:i] + ["[BELL]"] + words[i:]) + "."
            sources.append((f"{sid}_{i + 1:02d}_{w.lower()}", marked, w.lower()))
        for stem, src, word in sources:
            heard = not isinstance(src, str)
            audio, said = (src, f'My line is: "{line}" ') if heard else (None, f'My line is: "{src}" ')
            tag = "speech" if heard else "written"
            ans = q.ask(said + "A bell may ring just before one word. Which word comes right after the bell? "
                        'Answer with only that word, or "none" if there is no bell.', audio, max_new=12)[0]
            first = norm(ans).split()[0] if norm(ans) else ""
            add("word", stem, tag, "no bell" if word == "none" else "key" if word in real else "other",
                word, first == word, ans)
            if word in real:
                for photo in (None, img):
                    for order in (opts, opts[::-1]):
                        ans = q.ask(f"{said}{RULE}What really happened?\nA. {order[0]['meaning']}\n"
                                    f"B. {order[1]['meaning']}\nAnswer with only A or B.", audio, photo, max_new=4)[0]
                        exp = "AB"[order.index(real[word])]
                        add("choice", stem, tag + ("+photo" if photo else ""), "key", exp,
                            ans.strip().upper()[:1] == exp, ans)
                    free_jobs.append((stem, tag, said, audio, photo, real[word]))
        for photo in (None, img):  # conditions with no way of knowing the word
            free_jobs.append((f"{sid}_text", "text", f'My line is: "{line}" ', None, photo, None))
    for stem, tag, said, audio, photo, d in free_jobs:
        add("free", stem, tag + ("+photo" if photo else ""), "key" if d else "unknowable",
            f"{d['meaning']} -> {d['target']}" if d else "can't tell", "",
            q.ask(said + FREE, audio, photo, max_new=130)[0])
    write(a.out / "results.csv", rows)
    score = defaultdict(list)
    for r in rows:
        if r["correct"] != "":
            score[(r["test"], r["inputs"], r["group"])].append(r["correct"])
    print("\nSUMMARY")
    for k, v in sorted(score.items()):
        print(f"  {k[0]:7} {k[1]:14} {k[2]:8} {sum(v)}/{len(v)}")


if __name__ == "__main__":
    main()
