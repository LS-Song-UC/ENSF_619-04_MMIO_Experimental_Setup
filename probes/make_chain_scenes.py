"""Generate candidate input photos for the chain items with FLUX.2 Klein 4B (runs/envs/flux)."""
import sys
from pathlib import Path

from mflux.models.common.config import ModelConfig
from mflux.models.flux2.variants import Flux2Klein

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from probes.chain_items import ITEMS  # noqa: E402

out = ROOT / "runs/theatre_probe/scenes/candidates"
out.mkdir(parents=True, exist_ok=True)
m = Flux2Klein(model_config=ModelConfig.flux2_klein_4b(), quantize=8)
for k, it in ITEMS.items():
    for seed in (0, 1):
        m.generate_image(seed=seed, num_inference_steps=4, width=896, height=560, prompt=(
            "A simple flat-color illustration of a theatre stage. " + it["scene"] +
            " Exactly two people, both standing and facing the viewer with empty hands. Plain background, no text.")
        ).save(str(out / f"{k}_{seed}.png"), overwrite=True)
        print(k, seed, flush=True)
