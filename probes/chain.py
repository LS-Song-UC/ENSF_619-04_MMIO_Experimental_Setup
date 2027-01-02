"""Full chain on the development clips: voice -> StresSLM -> Qwen + photo -> FLUX. No energy measured.

Each stage runs in its own environment and reads only the previous stage's saved output:
  runs/envs/stress/bin/python probes/chain.py hear
  .venv/bin/python            probes/chain.py think --qwen <snapshot folder>
  runs/envs/flux/bin/python   probes/chain.py draw
Then judge runs/theatre_probe/chain/draw/sheet.png by eye.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from probes.chain_items import ITEMS, truth  # noqa: E402
from probes.chain_prompt import build, parse  # noqa: E402

BASE = ROOT / "runs/theatre_probe"
OUT = BASE / "chain"
PROMPT = "D_two_lines_unknown_examples"  # locked on the old scenes before these were run
ARTICLES = {"the", "a", "an"}  # never the word to change; rule fixed 2026-12-30, before this run


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(rows, indent=1) + "\n")


def load(name):
    return json.loads((OUT / name).read_text())


def norm(s):
    return s.lower().strip(' ."')


def hear(a):
    import librosa
    import soundfile as sf
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    from probes.stresslm_probe import QA, SL, SSD, words
    dev = "cuda" if torch.cuda.is_available() else "mps"
    proc = AutoProcessor.from_pretrained(QA[0], revision=QA[1])
    base = Qwen2AudioForConditionalGeneration.from_pretrained(QA[0], revision=QA[1], torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, SL[0], revision=SL[1]).to(dev, torch.bfloat16).eval()
    rows = []
    for f in sorted((BASE / "audio").glob("t[0-9]_*.wav")):
        item, spoken, take = f.stem.split("_")
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=16000)
        conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "x"},
                                             {"type": "text", "text": SSD.format(line=ITEMS[item]["line"])}]}]
        i = proc(text=[proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)], audio=[x],
                 sampling_rate=16000, return_tensors="pt", padding=True).to(dev)
        i["input_features"] = i["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            g = model.generate(**i, max_new_tokens=24, do_sample=False, top_p=None, top_k=None, temperature=None)
        raw = proc.batch_decode(g[:, i["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        heard = " ".join(w for w in words(raw) if w not in ARTICLES)
        rows.append(dict(clip=f.stem, item=item, spoken=spoken, take=int(take), raw=raw, heard=heard, ok=heard == spoken))
        print(f"HEAR {f.stem:11} {raw:22} -> {heard:8} {rows[-1]['ok']}", flush=True)
    save("1_hear.json", rows)
    print("HEAR total", sum(r["ok"] for r in rows), "/", len(rows))


def think(a):
    from PIL import Image

    from probes.theatre_probe import Qwen
    q, cache = Qwen(a.qwen), {}
    photo = {k: Image.open(BASE / "scenes" / f"{k}.png").convert("RGB").resize((896, 560)) for k in ITEMS}

    def ask(item, word, seen):
        k = (item, word, seen)
        if k not in cache:  # greedy decoding: same input, same answer
            cache[k] = q.ask(build(PROMPT, ITEMS[item]["line"], word), image=photo[item] if seen else None, max_new=80)[0]
        return cache[k], parse(cache[k])

    rows = []
    for h in load("1_hear.json"):
        want = truth(h["item"], h["spoken"])
        ans, p = ask(h["item"], h["heard"] or None, True)
        d = p["draw"].lower()
        rows.append({**h, "want": want, "answer": ans, "result": p["result"], "draw": p["draw"],
                     "think_ok": norm(p["result"]) == norm(want["result"]),
                     "draw_text_ok": want["recipient"] in d and want["object"] in d})
        print(f"THINK {h['clip']:11} {rows[-1]['think_ok']!s:5} {rows[-1]['draw_text_ok']!s:5} {ans!r}", flush=True)
    save("2_think.json", rows)
    print("THINK total", sum(r["think_ok"] for r in rows), "/", len(rows))
    abl = []
    for item, it in ITEMS.items():
        for word, seen in [(it["who"][0], False), (it["what"][0].split()[0], False), (None, True), (None, False)]:
            ans, p = ask(item, word, seen)
            lucky = bool(word) and norm(p["result"]) == norm(truth(item, word)["result"])
            abl.append(dict(item=item, stressed=word, photo=seen, answer=ans, unknown="unknown" in p["result"].lower(), lucky=lucky))
            print(f"MISSING {item} stress={word!s:6} photo={seen!s:5} unknown={abl[-1]['unknown']!s:5} lucky={lucky!s:5} {ans!r}", flush=True)
    save("2_think_missing_inputs.json", abl)


def draw(a):
    from mflux.models.common.config import ModelConfig
    from mflux.models.flux2.variants import Flux2Klein
    from PIL import Image, ImageDraw

    from mmio import config as cfg
    m = Flux2Klein(model_config=ModelConfig.flux2_klein_4b(), quantize=8)
    out = OUT / "draw"
    out.mkdir(parents=True, exist_ok=True)
    rows = load("2_think.json")
    sheet = Image.new("RGB", (4 * 390, 3 * 420), "white")
    pen = ImageDraw.Draw(sheet)
    for n, r in enumerate(rows):
        x, y = n % 4 * 390, n // 4 * 420
        pen.text((x + 4, y + 6), f"{r['clip']}   want: {r['want']['result']}", fill="black")
        if not r["draw"] or "unknown" in r["draw"].lower():
            print("DRAW", r["clip"], "skipped: nothing to draw", flush=True)
            continue
        f = out / f"{r['clip']}.png"
        m.generate_image(seed=r["take"], prompt=cfg.JANUS_TEMPLATE.format(answer=r["draw"]), num_inference_steps=4,
                         width=768, height=768).save(str(f), overwrite=True)
        sheet.paste(Image.open(f).convert("RGB").resize((384, 384)), (x, y + 26))
        print("DRAW", r["clip"], r["draw"], flush=True)
    sheet.save(out / "sheet.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["hear", "think", "draw"])
    ap.add_argument("--qwen", help="snapshot folder (think only)")
    a = ap.parse_args()
    {"hear": hear, "think": think, "draw": draw}[a.stage](a)
