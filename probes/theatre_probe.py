"""Go/no-go probe for the theatre task. No energy is measured.

  python probes/theatre_probe.py hear    # can Qwen hear the stress, and use it?
  python probes/theatre_probe.py speak   # can Qwen produce a requested stress?
  python probes/theatre_probe.py draw    # can Janus draw who is facing whom?

Add --scene s1 or --scene s2 to run half of a test, e.g. two halves in parallel.
Clips are <name>_<take>.<ext> in --audio. `hear` writes hear.csv; the word and
choice tests are scored automatically, the free answers are scored by hand.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mmio import config as cfg, device as dev  # noqa: E402
from mmio.pipeline import Session, _import_janus  # noqa: E402
from probes.theatre_items import QUESTION, SCENES  # noqa: E402

ALL_SCENES = tuple(SCENES)
BASE = ROOT / "runs/theatre_probe"
EXTS = {".wav", ".m4a", ".aiff", ".aif", ".caf", ".mp3", ".qta"}


def load_clips(folder: Path, out: Path) -> dict[str, list[tuple[str, np.ndarray]]]:
    """name -> [(take, 16 kHz mono audio)]. Converts copies; originals are untouched."""
    conv = out / "wav16k"
    conv.mkdir(parents=True, exist_ok=True)
    known = [n for s in SCENES.values() for n in s["deliveries"]]
    clips = defaultdict(list)
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in EXTS:
            continue
        if any(f.stem.startswith(s + "_") for s in ALL_SCENES if s not in SCENES):
            continue  # belongs to the scene not being run
        name = next((n for n in known if f.stem == n or f.stem.startswith(n + "_")), None)
        if name is None:
            print(f"WARNING: ignoring {f.name}: name not recognised")
            continue
        wav = conv / f"{f.stem}.wav"
        if shutil.which("afconvert"):
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                            str(f), str(wav)], check=True)
        else:  # cluster: expects clips already converted on the Mac
            shutil.copy(f, wav)
        audio, sr = sf.read(wav, dtype="float32")
        if sr != 16000 or audio.ndim != 1:
            raise SystemExit(f"{f.name}: need 16 kHz mono; convert it on the Mac first")
        peak = float(np.abs(audio).max())
        note = "  CLIPPED?" if peak > 0.99 else "  VERY QUIET" if peak < 0.05 else ""
        print(f"clip {f.stem:16} {len(audio) / sr:5.2f} s  peak {peak:.2f}{note}")
        clips[name].append((f.stem, audio))
    missing = [n for n in known if n not in clips]
    if missing:
        print("WARNING: no clip for", ", ".join(missing))
    if not clips:
        raise SystemExit(f"no usable clips in {folder}")
    return clips


class Qwen:
    def __init__(self, model_id: str):
        from transformers import Qwen2_5OmniForConditionalGeneration as M, Qwen2_5OmniProcessor as P
        self.m = M.from_pretrained(model_id, torch_dtype=getattr(torch, cfg.QWEN_DTYPE),
                                   device_map=dev.pick(), attn_implementation=cfg.QWEN_ATTN_IMPL).eval()
        self.p = P.from_pretrained(model_id)

    @torch.inference_mode()
    def ask(self, text, audio=None, image=None, speak=False, seed=0, max_new=200):
        content = ([{"type": "audio", "audio": "a"}] if audio is not None else []) + \
                  ([{"type": "image", "image": "i"}] if image is not None else []) + \
                  [{"type": "text", "text": text}]
        conv = [{"role": "system", "content": [{"type": "text", "text": cfg.SYSTEM_PROMPT}]},
                {"role": "user", "content": content}]
        prompt = self.p.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        x = self.p(text=prompt, audio=None if audio is None else [audio],
                   images=None if image is None else [image], return_tensors="pt", padding=True
                   ).to(self.m.device).to(self.m.dtype)
        torch.manual_seed(seed)
        r = self.m.generate(**x, return_audio=speak,
                            **{**cfg.QWEN_GEN, "thinker_max_new_tokens": max_new})
        seq, wav = r if speak else (r, None)
        seq = getattr(seq, "sequences", seq)
        ans = self.p.batch_decode(seq[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        return ans, None if wav is None else wav.reshape(-1).float().cpu().numpy()


def norm(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum() or c in "' ").strip()


def hear(a, out):
    clips = load_clips(a.audio, out)
    q, rows = Qwen(a.qwen), []

    def add(**r):
        rows.append(r)
        print(f"{r['test']:14} {r['clip']:16} {r['inputs']:14} "
              f"{'' if r['correct'] == '' else 'OK ' if r['correct'] else 'no '} {r['answer']!r}", flush=True)

    for scene in SCENES.values():
        line, dels = scene["line"], scene["deliveries"]
        img = Image.open(BASE / "scenes" / scene["image"]).convert("RGB")
        real = [d for d in dels.values() if d["word"] != "none"]
        full = QUESTION.format(line=line)
        for inputs, im in () if a.clips_only else (("text", None), ("text+photo", img)):
            add(test="free", clip=line[:14], inputs=inputs, expected="", correct="",
                answer=q.ask(full, image=im)[0])
        for name, d in dels.items():
            # A clip-free control: stress written in capitals. Tests reasoning without hearing.
            # The neutral line has no capitals, so its written form is the text condition above.
            sources = ([] if d["word"] == "none" or a.clips_only else [(f"{name}:written", None)]) + clips.get(name, [])
            for stem, audio in sources:
                heard = audio is not None
                said = f'The line is: "{line}"' if heard else f'The line, with the stressed word in capitals: "{d["marked"]}"'
                tag = "speech" if heard else "caps"
                if heard:
                    ans = q.ask(f"{said} Which one word does the speaker stress most? Answer with only "
                                'that word, or "none" if no word stands out.', audio)[0]
                    add(test="word", clip=stem, inputs=tag, expected=d["word"],
                        correct=norm(ans) == d["word"], answer=ans)
                if d["word"] != "none":
                    for photo in (None, img):
                        for order in (real, real[::-1]):  # both orders, to expose position bias
                            ans = q.ask(f"{said} What does the way it is said imply?\n"
                                        f"A. {order[0]['meaning']}\nB. {order[1]['meaning']}\n"
                                        "Answer with only A or B.", audio, photo)[0]
                            exp = "AB"[order.index(d)]
                            add(test="choice", clip=stem, inputs=tag + ("+photo" if photo else ""),
                                expected=exp, correct=ans.strip().upper()[:1] == exp, answer=ans)
                prompt = full if heard else full.replace(line, d["marked"])
                for photo in (None, img):
                    add(test="free", clip=stem, inputs=tag + ("+photo" if photo else ""),
                        expected=f"{d.get('meaning', 'no clear stress')} -> {d.get('target', 'none')}",
                        correct="", answer=q.ask(prompt, audio, photo)[0])
    write(out / "hear.csv", rows)
    score = defaultdict(list)
    for r in rows:
        if r["correct"] != "":
            kind = "neutral" if "neutral" in r["clip"] else "stressed"
            score[(r["test"], r["inputs"], kind)].append(r["correct"])
    print("\nSUMMARY (choice: chance is 50%, and a constant answer also scores 50%)")
    for k, v in sorted(score.items()):
        print(f"  {k[0]:7} {k[1]:13} {k[2]:9} {sum(v)}/{len(v)}")


def speak(a, out):
    q, rows = Qwen(a.qwen), []
    for scene in SCENES.values():
        for name, d in scene["deliveries"].items():
            for seed in range(a.seeds):
                ask = (f'Say exactly this line and nothing else: "{d["marked"]}"' +
                       ("" if d["word"] == "none" else f' Put strong stress on the word "{d["word"]}".'))
                ans, wav = q.ask(ask, speak=True, seed=seed)
                rows.append(dict(intended=d["word"], seed=seed, text=ans, name=name, wav=wav))
                print(name, seed, repr(ans), flush=True)
    # Shuffled numeric names so the listener cannot see the intended word.
    for i, j in enumerate(np.random.default_rng(a.shuffle_seed).permutation(len(rows))):
        rows[j]["file"] = f"clip_{i:02d}.wav"
        sf.write(out / rows[j]["file"], rows[j].pop("wav"), cfg.QWEN_AUDIO_OUT_RATE)
    rows.sort(key=lambda r: r["file"])
    write(out / "key.csv", rows)
    write(out / "listen.csv", [dict(file=r["file"], word_heard="") for r in rows])


def draw(a, out):
    P = _import_janus()
    from transformers import AutoModelForCausalLM
    d = dev.pick()
    ns = types.SimpleNamespace(
        device=d, janus_proc=P.from_pretrained(a.janus),
        janus=AutoModelForCausalLM.from_pretrained(a.janus, trust_remote_code=True)
        .to(getattr(torch, cfg.JANUS_DTYPE)).to(d).eval())
    names = [(n, x) for s in SCENES.values() for n, x in s["deliveries"].items() if "staging" in x]
    sheet = Image.new("RGB", (a.seeds * 390, len(names) * 390), "white")
    for r, (name, x) in enumerate(names):
        for seed in range(a.seeds):
            px, _ = Session._janus_generate(ns, x["staging"], seed)
            im = Image.fromarray(px)
            im.save(out / f"{name}_{seed}.png")
            sheet.paste(im, (seed * 390, r * 390))
            print(name, seed, flush=True)
    sheet.save(out / "sheet.png")


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["hear", "speak", "draw"])
    ap.add_argument("--audio", type=Path, default=BASE / "audio")
    ap.add_argument("--out", type=Path, help="default: runs/theatre_probe/<test>")
    ap.add_argument("--qwen", default=cfg.QWEN_ID)
    ap.add_argument("--janus", default=cfg.JANUS_ID)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--scene", choices=sorted(SCENES), help="only this scene")
    ap.add_argument("--clips-only", action="store_true",
                    help="skip the written controls (greedy, so they never change for a given model)")
    ap.add_argument("--shuffle-seed", type=int, default=None)
    a = ap.parse_args()
    out = a.out or BASE / (a.test + (f"_{a.scene}" if a.scene else ""))
    if a.scene:
        SCENES = {a.scene: SCENES[a.scene]}
    out.mkdir(parents=True, exist_ok=True)
    {"hear": hear, "speak": speak, "draw": draw}[a.test](a, out)
