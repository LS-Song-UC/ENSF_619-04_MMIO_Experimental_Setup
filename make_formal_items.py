"""Add the formal items to stimuli/theatre/items.json from the approved pictures and the new recordings.

    runs/envs/arc/bin/python make_formal_items.py --audio "<folder with the recordings>"

Take 1 is used for every item. To use take 2 because take 1 is damaged (noise, clipping, a misread line), name it with
--take2 f3_pink and log the reason in DECISIONS.md. Never switch takes because of a model's answer.
Development items and files are left as they are. Refuses to replace formal items that already exist.
"""
import argparse
import json
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from theatre import config as cfg
from theatre.formal_scenes import PICTURES, SCENES
from theatre.items import sha256

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--audio", type=Path, required=True)
ap.add_argument("--take2", nargs="*", default=[])
a = ap.parse_args()
data = json.loads(cfg.ITEMS_FILE.read_text())
if any(i["set"] == "formal" for i in data["items"]):
    raise SystemExit("items.json already has formal items.")
jobs = []
for k, s in SCENES.items():
    (who, alt_who), (what, alt_what) = s["who"], s["what"]
    for word, target in ((who, f"Give the {alt_who} the {what}."), (what.split()[0], f"Give the {who} the {alt_what}.")):
        name = f"{k}_{word}"
        jobs.append((k, s, name, word, target, a.audio / f"{name}_{2 if name in a.take2 else 1}.wav"))
missing = [str(j[-1]) for j in jobs if not j[-1].exists()]
if missing:
    raise SystemExit("missing recordings:\n" + "\n".join(missing))
new = []
for k, s, name, word, target, src in jobs:
    image, clip = cfg.STIMULI / "images" / f"{k}.png", cfg.STIMULI / "audio" / f"{name}.wav"
    shutil.copy(cfg.REPO_ROOT / "runs/theatre_formal/scenes" / f"{k}_{PICTURES[k]}.png", image)
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    peak = float(np.abs(x).max())
    x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=cfg.AUDIO_IN_RATE)
    sf.write(clip, x, cfg.AUDIO_IN_RATE, subtype="PCM_16")
    seconds = round(len(x) / cfg.AUDIO_IN_RATE, 3)
    print(f"{name:16} {seconds:5.2f} s  peak {peak:.2f}{'  CLIPPED?' if peak > 0.99 else ''}{'  QUIET' if peak < 0.05 else ''}")
    new.append({
        "id": name, "set": "formal", "scene": k, "line": s["line"], "stressed": word, "target": target,
        "description": s["scene"], "person": list(s["who"]), "object": list(s["what"]),
        "audio": {"path": f"audio/{clip.name}", "sha256": sha256(clip), "seconds": seconds, "source": src.name},
        "image": {"path": f"images/{image.name}", "sha256": sha256(image)},
    })
data["items"] += new
cfg.ITEMS_FILE.write_text(json.dumps(data, indent=1) + "\n")
print(len(new), "formal items added")
