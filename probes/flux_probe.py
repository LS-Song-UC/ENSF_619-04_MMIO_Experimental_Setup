"""FLUX.2 Klein 4B on the prompts Janus already drew, same template. No energy measured.

draw  text only, exactly what Janus received      -> runs/theatre_probe/flux/
edit  the same instruction plus the input scene as a reference image
Run in runs/envs/flux (MLX, 8-bit). FLUX seeds do not correspond to Janus seeds.
"""
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
from mflux.models.common.config import ModelConfig
from mflux.models.flux2.variants import Flux2Klein, Flux2KleinEdit
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mmio import config as cfg  # noqa: E402
from probes.theatre_items import SCENES  # noqa: E402

BASE, SEEDS, SIDE = ROOT / "runs/theatre_probe", (0, 1, 2), 768


def main():
    out = BASE / "flux"
    out.mkdir(parents=True, exist_ok=True)
    items = [(n, d, s) for s in SCENES.values() for n, d in s["deliveries"].items() if "staging" in d]
    sheet = Image.new("RGB", (390 * (len(SEEDS) + 1), 390 * len(items)), "white")
    for mode in ("draw", "edit"):
        t = time.time()
        M = Flux2Klein if mode == "draw" else Flux2KleinEdit
        model = M(model_config=ModelConfig.flux2_klein_4b(), quantize=8)
        print(f"{mode}: loaded in {time.time() - t:.0f} s", flush=True)
        for r, (name, d, s) in enumerate(items):
            for seed in SEEDS if mode == "draw" else (0,):
                kw = {}
                prompt = cfg.JANUS_TEMPLATE.format(answer=d["staging"])
                if mode == "edit":
                    kw["image_paths"] = [str(BASE / "scenes" / s["image"])]
                    prompt = ("Keep this scene, its people and its objects unchanged. Add one more person, an actor in "
                              f"a black shirt, standing on the stage and turned to face {d['target']}. Same drawing style.")
                t = time.time()
                w, h = (SIDE, SIDE) if mode == "draw" else (672, 448)
                im = model.generate_image(seed=seed, prompt=prompt, num_inference_steps=4, width=w, height=h, **kw)
                f = out / f"{mode}_{name}_{seed}.png"
                im.save(str(f))
                p = Image.open(f).convert("RGB")
                p.thumbnail((384, 384))
                sheet.paste(p, (390 * (seed if mode == "draw" else len(SEEDS)), 390 * r))
                print(f"{f.name} {time.time() - t:.1f} s", flush=True)
        print(f"{mode}: MLX peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        del model
        mx.clear_cache()
    sheet.save(out / "sheet.png")
    print(f"process peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
