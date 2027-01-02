"""Can Qwen answer with just the corrected line, spoken clearly? No energy measured.

Same inputs as the chain (stressed word as text + photo), but a one-line reply, because Qwen voices
its entire answer. Clips get shuffled names; fill in listen.csv before opening key.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mmio import config as cfg  # noqa: E402
from probes.chain_items import ITEMS, truth  # noqa: E402
from probes.chain_prompt import build  # noqa: E402
from probes.theatre_probe import BASE, Qwen, write  # noqa: E402

PROMPT = "F_one_line"  # locked on the old scenes

ap = argparse.ArgumentParser()
ap.add_argument("--qwen", required=True)
a = ap.parse_args()
out = BASE / "voice_7b"
out.mkdir(parents=True, exist_ok=True)
q, rows, wavs = Qwen(a.qwen), [], []
for k, it in ITEMS.items():
    img = Image.open(BASE / "scenes" / f"{k}.png").convert("RGB").resize((896, 560))
    for word in (it["who"][0], it["what"][0].split()[0]):
        text, wav = q.ask(build(PROMPT, it["line"], word), image=img, speak=True,
                          seed=0, max_new=40)
        want = truth(k, word)["result"]
        rows.append(dict(file="", item=k, stressed=word, text=text, want=want,
                         text_ok=text.lower().strip(' ."') == want.lower().strip(".")))
        wavs.append(wav)
        print(f"VOICE {k} {word:6} {rows[-1]['text_ok']!s:5} {len(wav) / cfg.QWEN_AUDIO_OUT_RATE:4.1f} s  {text!r}", flush=True)
for n, j in enumerate(np.random.default_rng().permutation(len(rows)), 1):
    rows[j]["file"] = f"voice_{n}.wav"
    sf.write(out / rows[j]["file"], wavs[j], cfg.QWEN_AUDIO_OUT_RATE)
rows.sort(key=lambda r: r["file"])
write(out / "key.csv", rows)
write(out / "listen.csv", [dict(file=r["file"], words_heard="", clear_1_to_5="", comments="") for r in rows])
