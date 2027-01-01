"""Build stimuli/theatre/ (16 kHz clips, scene images, items.json) from the development material.

Run on the Mac: runs/envs/arc/bin/python make_theatre_items.py
Take 1 is used for every item, by rule, so no take is ever picked for its result.
"""
import json
import shutil

import librosa
import soundfile as sf

from probes.chain_items import ITEMS, truth
from theatre import config as cfg
from theatre.items import sha256

SRC = cfg.REPO_ROOT / "runs/theatre_probe"
out = []
for scene, it in ITEMS.items():
    image = cfg.STIMULI / "images" / f"{scene}.png"
    shutil.copy(SRC / "scenes" / f"{scene}.png", image)
    for word in (it["who"][0], it["what"][0].split()[0]):
        x, sr = sf.read(SRC / f"audio/{scene}_{word}_1.wav", dtype="float32", always_2d=True)
        x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=cfg.AUDIO_IN_RATE)
        clip = cfg.STIMULI / "audio" / f"{scene}_{word}.wav"
        sf.write(clip, x, cfg.AUDIO_IN_RATE, subtype="PCM_16")
        out.append({
            "id": f"{scene}_{word}", "set": "dev", "scene": scene, "line": it["line"], "stressed": word,
            "target": truth(scene, word)["result"], "description": it["scene"],
            "person": list(it["who"]), "object": list(it["what"]),
            "audio": {"path": f"audio/{clip.name}", "sha256": sha256(clip), "seconds": round(len(x) / cfg.AUDIO_IN_RATE, 3)},
            "image": {"path": f"images/{image.name}", "sha256": sha256(image)},
        })
cfg.ITEMS_FILE.write_text(json.dumps({"items": out}, indent=1) + "\n")
print(len(out), "items ->", cfg.ITEMS_FILE)
