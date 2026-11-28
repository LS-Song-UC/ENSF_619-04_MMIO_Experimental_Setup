"""Generate and fingerprint the input stimuli. Run on the client Mac.

    python3 make_stimuli.py            # build audio + image + manifest
    python3 make_stimuli.py --check    # verify committed files match the manifest

Audio: macOS `say` reads TYPED_PROMPT verbatim; `afconvert` writes a 16 kHz
mono 16-bit PCM WAV. Image: a deterministic PIL drawing of the scene.
The committed files are canonical: another Mac or macOS release may produce
different audio bytes, so formal runs check hashes rather than regenerate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from mmio import config as cfg


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_audio(out: Path) -> dict:
    if platform.system() != "Darwin":
        sys.exit("Audio generation needs macOS `say` and `afconvert`.")
    with tempfile.TemporaryDirectory() as tmp:
        aiff = Path(tmp) / "prompt.aiff"
        say_cmd = ["say", "-v", cfg.TTS_VOICE, "-r", str(cfg.TTS_RATE_WPM),
                   "-o", str(aiff), cfg.TYPED_PROMPT]
        conv_cmd = ["afconvert", "-f", "WAVE", "-d",
                    f"LEI16@{cfg.AUDIO_SAMPLE_RATE}", "-c", "1", str(aiff), str(out)]
        subprocess.run(say_cmd, check=True)
        subprocess.run(conv_cmd, check=True)
    with wave.open(str(out), "rb") as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
    assert sr == cfg.AUDIO_SAMPLE_RATE and ch == 1 and width == 2, (sr, ch, width)
    return {
        "path": str(out.relative_to(cfg.REPO_ROOT)),
        "sha256": sha256(out),
        "duration_s": round(n / sr, 4),
        "sample_rate_hz": sr,
        "channels": ch,
        "sample_width_bytes": width,
        "content": "TYPED_PROMPT read verbatim",
        "tts": {
            "engine": "macOS say",
            "voice": cfg.TTS_VOICE,
            "rate_wpm": cfg.TTS_RATE_WPM,
            "macos_version": platform.mac_ver()[0],
            "commands": [" ".join(say_cmd[:-3]) + " -o <out.aiff> <TYPED_PROMPT>",
                         " ".join(conv_cmd[:-2]) + " <in.aiff> <out.wav>"],
        },
    }


def build_image(out: Path) -> dict:
    """Oblique drawing: a blue cylinder standing on the top face of a yellow cube."""
    w, h = cfg.INPUT_IMAGE_SIZE
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    ink = (40, 40, 40)

    # Yellow cube: front face, top face, right face (depth offset +48, -32).
    x0, y0, s, dx, dy = 144, 232, 160, 48, -32
    front = [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)]
    top = [(x0, y0), (x0 + s, y0), (x0 + s + dx, y0 + dy), (x0 + dx, y0 + dy)]
    right = [(x0 + s, y0), (x0 + s + dx, y0 + dy), (x0 + s + dx, y0 + s + dy), (x0 + s, y0 + s)]
    d.polygon(front, fill=(240, 200, 30), outline=ink, width=3)
    d.polygon(top, fill=(255, 225, 80), outline=ink, width=3)
    d.polygon(right, fill=(200, 165, 20), outline=ink, width=3)

    # Blue cylinder centred on the cube's top face.
    cx, base_y, rx, ry, height = 248, 216, 55, 15, 130
    top_y = base_y - height
    d.ellipse([cx - rx, base_y - ry, cx + rx, base_y + ry], fill=(30, 70, 190), outline=ink, width=3)
    d.rectangle([cx - rx, top_y, cx + rx, base_y], fill=(40, 90, 220))
    d.line([(cx - rx, top_y), (cx - rx, base_y)], fill=ink, width=3)
    d.line([(cx + rx, top_y), (cx + rx, base_y)], fill=ink, width=3)
    d.ellipse([cx - rx, top_y - ry, cx + rx, top_y + ry], fill=(90, 140, 255), outline=ink, width=3)

    img.save(out, format="PNG", optimize=False)
    return {
        "path": str(out.relative_to(cfg.REPO_ROOT)),
        "sha256": sha256(out),
        "width": w,
        "height": h,
        "mode": "RGB",
        "content": "Blue cylinder resting on top of a yellow cube, white background",
        "renderer": "PIL ImageDraw (make_stimuli.build_image)",
    }


def task_block() -> dict:
    return {
        "system_prompt": cfg.SYSTEM_PROMPT,
        "typed_prompt": cfg.TYPED_PROMPT,
        "reference_answer": cfg.REFERENCE_ANSWER,
        "required_facts": cfg.REQUIRED_FACTS,
        "scoring_criteria": cfg.SCORING_CRITERIA,
        "output_config": {
            "qwen_audio_out_rate_hz": cfg.QWEN_AUDIO_OUT_RATE,
            "janus_image_size": cfg.JANUS_GEN["img_size"],
            "janus_template": cfg.JANUS_TEMPLATE,
        },
    }


def check() -> int:
    manifest = json.loads(cfg.STIMULUS_MANIFEST.read_text())
    problems = []
    for key, expected in task_block().items():
        if manifest["task"].get(key) != expected:
            problems.append(f"task.{key} differs from mmio/config.py")
    for kind in ("audio", "image"):
        entry = manifest[kind]
        path = cfg.REPO_ROOT / entry["path"]
        if not path.exists():
            problems.append(f"{kind}: missing {path}")
        elif sha256(path) != entry["sha256"]:
            problems.append(f"{kind}: hash mismatch for {path}")
    for p in problems:
        print("FAIL", p)
    if not problems:
        print("OK: stimuli match manifest", manifest["audio"]["sha256"][:12],
              manifest["image"]["sha256"][:12])
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify files against the manifest only")
    args = ap.parse_args()
    if args.check:
        return check()

    cfg.STIMULI_DIR.mkdir(exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": task_block(),
        "audio": build_audio(cfg.AUDIO_STIMULUS),
        "image": build_image(cfg.IMAGE_STIMULUS),
    }
    cfg.STIMULUS_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("audio", "image")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
