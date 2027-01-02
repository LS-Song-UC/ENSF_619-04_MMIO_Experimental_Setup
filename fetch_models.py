"""Download the pinned models (about 55 GB), or check offline that everything a job needs is in place.

    python fetch_models.py           login node, needs internet; safe to rerun
    python fetch_models.py --check   no internet or GPU needed; the Slurm job runs this first
"""
import argparse
import importlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import snapshot_download

from theatre import config as cfg
from theatre.items import load_items

SKIP = {"flux": ["flux-2-klein-4b.safetensors", "*.jpg"]}  # a second copy of the weights in another format


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = []
    for name, (repo, sha) in cfg.MODELS.items():
        try:
            d = Path(snapshot_download(repo, revision=sha, ignore_patterns=SKIP.get(name), local_files_only=a.check))
        except Exception as e:  # noqa: BLE001
            bad.append(f"{repo}: {type(e).__name__}: {e}")
            continue
        for index in d.rglob("*.safetensors.index.json"):  # an interrupted download leaves shards missing
            for shard in set(json.loads(index.read_text())["weight_map"].values()):
                if not (index.parent / shard).exists():
                    bad.append(f"{repo}: missing {shard}")
        gb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e9
        print(f"{name:14} {gb:5.1f} GB  {d}")
    if a.check:
        for line in (cfg.REPO_ROOT / "requirements-arc.txt").read_text().splitlines():
            if "==" in line:
                pkg, want = line.split("#")[0].strip().split("==")
                try:
                    have = version(pkg).split("+")[0]
                except Exception:  # noqa: BLE001
                    have = "not installed"
                if have != want:
                    bad.append(f"{pkg}: need {want}, have {have}")
        for mod in ("diffusers", "transformers", "peft", "codecarbon", "pynvml", "librosa"):
            try:
                importlib.import_module(mod)
            except Exception as e:  # noqa: BLE001
                bad.append(f"import {mod}: {e}")
        print(len(load_items("dev")), "development items match items.json")
    for b in bad:
        print("PROBLEM:", b)
    print("NOT READY" if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
