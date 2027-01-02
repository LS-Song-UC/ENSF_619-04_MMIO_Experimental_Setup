"""Draw candidate pictures for the formal scenes with FLUX.2 Klein 4B on the Mac.

    runs/envs/flux/bin/python make_formal_scenes.py 0 1        seeds 0 and 1, all scenes
    runs/envs/flux/bin/python make_formal_scenes.py 0 f4       one scene

Rule, set before drawing: use the lowest seed that shows the right people, objects, colours and positions.
"""
import sys

from mflux.models.common.config import ModelConfig
from mflux.models.flux2.variants import Flux2Klein

from pathlib import Path
from theatre.formal_scenes import SCENES

out = Path(__file__).resolve().parent / "runs/theatre_formal/scenes"
out.mkdir(parents=True, exist_ok=True)
m = Flux2Klein(model_config=ModelConfig.flux2_klein_4b(), quantize=8)
only = [x for x in sys.argv[1:] if x in SCENES] or list(SCENES)
for seed in [int(x) for x in sys.argv[1:] if x not in SCENES] or [0]:
    for k, s in ((k, SCENES[k]) for k in only):
        m.generate_image(seed=seed, num_inference_steps=4, width=896, height=560, prompt=(
            "A simple flat-color illustration of a theatre stage. " + s["scene"] +
            " Exactly two people, both standing and facing the viewer with empty hands. Plain background, no text.")
        ).save(str(out / f"{k}_{seed}.png"), overwrite=True)
        print(k, seed, flush=True)
