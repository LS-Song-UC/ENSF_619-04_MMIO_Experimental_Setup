"""Insert a bell before one word of each neutral recording (theatre probe).

Output: runs/theatre_probe/bell/clips/<scene>_<word position>_<word>_<take>.wav, plus
<scene>_00_none_<take>.wav with no bell, and cuts.csv with the exact times. The speech
is unaltered apart from the cut, so the bell is the only difference between clips.
"""
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from probes.theatre_items import SCENES  # noqa: E402

SR, BELL_S, GAP_S, BELL_PEAK = 16000, 0.60, 0.15, 0.6
BASE = ROOT / "runs/theatre_probe"


def bell() -> np.ndarray:
    t = np.arange(int(BELL_S * SR)) / SR
    partials = [(1.0, 1.0, 5), (2.0, 0.6, 7), (2.76, 0.45, 9), (5.4, 0.25, 14)]
    x = sum(a * np.sin(2 * np.pi * 1050 * r * t) * np.exp(-d * t) for r, a, d in partials)
    x[-800:] *= np.linspace(1, 0, 800)
    return (BELL_PEAK * x / np.abs(x).max()).astype("float32")


def word_spans(audio, words, proc, model):
    """CTC forced alignment: [(first frame, last frame)] per word, in seconds."""
    x = proc(audio, sampling_rate=SR, return_tensors="pt").input_values
    with torch.inference_mode():
        lp = torch.log_softmax(model(x).logits[0], -1).numpy()
    vocab = proc.tokenizer.get_vocab()
    text = "|".join(w.upper() for w in words)
    ids = [vocab["<pad>"]]
    for c in text:
        ids += [vocab[c], vocab["<pad>"]]
    T, S = len(lp), len(ids)
    score, back = np.full((T, S), -np.inf), np.zeros((T, S), int)
    score[0, 0], score[0, 1] = lp[0, ids[0]], lp[0, ids[1]]
    for t in range(1, T):
        for s in range(S):
            prev = [s, s - 1] + ([s - 2] if s % 2 and s >= 3 and ids[s] != ids[s - 2] else [])
            prev = [p for p in prev if p >= 0]
            b = max(prev, key=lambda p: score[t - 1, p])
            score[t, s], back[t, s] = score[t - 1, b] + lp[t, ids[s]], b
    s = S - 1 if score[-1, -1] > score[-1, -2] else S - 2
    path = [s]
    for t in range(T - 1, 0, -1):
        s = back[t, s]
        path.append(s)
    path = np.array(path[::-1])
    step, spans, pos = len(audio) / SR / T, [], 0
    for w in words:
        a, b = 2 * pos + 1, 2 * (pos + len(w) - 1) + 1
        hit = np.where((path >= a) & (path <= b))[0]
        spans.append((hit[0] * step, (hit[-1] + 1) * step))
        pos += len(w) + 1
    return spans


def quietest(audio, lo, hi) -> int:
    n = 160
    c = range(max(int(lo * SR), n), max(int(hi * SR), int(lo * SR) + 1), 40)
    return min(c, key=lambda i: float((audio[i - n:i + n] ** 2).mean()))


if __name__ == "__main__":
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    name = "facebook/wav2vec2-base-960h"
    proc, model = Wav2Vec2Processor.from_pretrained(name), Wav2Vec2ForCTC.from_pretrained(name).eval()
    out = BASE / "bell/clips"
    out.mkdir(parents=True, exist_ok=True)
    rows, ring, gap = [], bell(), np.zeros(int(GAP_S * SR), "float32")
    for sid, scene in SCENES.items():
        words = re.findall(r"[A-Za-z']+", scene["line"])
        for take in (1, 2):
            with tempfile.TemporaryDirectory() as t:
                subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                                str(BASE / f"audio/{sid}_neutral_{take}.m4a"), f"{t}/a.wav"], check=True)
                audio, _ = sf.read(f"{t}/a.wav", dtype="float32")
            audio = audio / np.abs(audio).max() * 0.7
            spans = word_spans(audio, words, proc, model)
            sf.write(out / f"{sid}_00_none_{take}.wav", audio, SR)
            for i, w in enumerate(words):
                lo = spans[i - 1][1] - 0.02 if i else max(spans[0][0] - 0.12, 0.02)
                cut = quietest(audio, lo, spans[i][0] + 0.01)
                left, right = audio[:cut].copy(), audio[cut:].copy()
                f = np.linspace(0, 1, 80, dtype="float32")
                left[-80:] *= f[::-1]
                right[:80] *= f
                stem = f"{sid}_{i + 1:02d}_{w.lower()}_{take}"
                sf.write(out / f"{stem}.wav", np.concatenate([left, gap, ring, gap, right]), SR)
                rows.append(dict(clip=stem, word=w.lower(), cut_s=round(cut / SR, 3),
                                 bell_on_s=round(cut / SR + GAP_S, 3),
                                 word_on_s=round(cut / SR + 2 * GAP_S + BELL_S, 3)))
            print(sid, take, " ".join(f"{w}[{a:.2f}-{b:.2f}]" for w, (a, b) in zip(words, spans)))
    with (BASE / "bell/cuts.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(len(rows), "bell clips in", out)
