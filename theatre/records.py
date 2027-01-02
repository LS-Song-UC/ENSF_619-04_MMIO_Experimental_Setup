"""Trial records of the theatre task (standard library only)."""
import csv
import hashlib
import json

from mmio import config as shared
from mmio.records import append_jsonl, write_json  # noqa: F401  re-exported for the pipeline

from . import config as cfg
from .items import grade_answer, score_parts

FIELDS = [
    "phase", "session_id", "attempt_id", "retry_of", "block", "position", "group_size", "condition_id", "mode",
    "speech_in", "image_in", "speech_out", "image_out", "item", "repeat", "scene", "stressed", "target",
    "order_seed", "block_seed", "status", "error_stage", "error", "telemetry_valid",
    # energy (Wh) and time: whole request, then per stage
    "elapsed_s", "gpu_Wh", "mean_gpu_W", "cpu_Wh", "ram_Wh", "combined_Wh", "nvml_gpu_Wh", "cc_duration_s",
    "cc_emissions_kgCO2e", "ab_scenario_gCO2e", "listener_Wh", "qwen_Wh", "flux_Wh",
    "t_listener_s", "t_qwen_s", "t_flux_s", "peak_gpu_mem_GB",
    # outputs
    "listener_raw", "heard", "input_tokens", "text_tokens", "text_truncated", "distinct_answers", "answer", "image_prompt",
    "audio_path", "audio_duration_s", "image_path",
    # scoring (SCORING.md): auto_* is a first pass; score_* is filled in after the run
    "auto_answer", "auto_changed", "auto_follows_stress", "auto_real_alternative",
    "score_follows_stress", "score_real_alternative", "score_speech", "score_image", "score_notes",
]


def initial_scores(cond, out: dict, item: dict) -> dict:
    """'pending' if produced, 'not requested' if disabled, 0 if requested but missing."""
    def state(requested, key):
        return "not requested" if not requested else "pending" if key in out else 0
    auto = {"auto_answer": grade_answer(out["answer"], item["target"]), **score_parts(out["answer"], item)} \
        if "answer" in out else {}
    return {**auto, "score_follows_stress": state(True, "answer"), "score_real_alternative": state(True, "answer"),
            "score_speech": state(cond.speech_out, "speech"),
            "score_image": state(cond.image_out, "image")}


def append_row(path, row: dict) -> None:
    unknown = set(row) - set(FIELDS)
    if unknown:
        raise KeyError(f"unknown fields: {sorted(unknown)}")
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: "" if row.get(k) is None else row[k] for k in FIELDS})


def frozen_settings() -> dict:
    names = ("MODELS", "DTYPE", "ATTN", "LISTENER_PROMPT", "LISTENER_MAX_NEW", "ARTICLES", "SYSTEM_PROMPT", "RULE",
             "NOTE", "WRITTEN_SCENE", "QWEN_GEN", "IMAGE_PROMPT", "FLUX_GEN", "CONTROLS", "GROUP_SIZES", "SEED_STAGES")
    return {**{n: getattr(cfg, n) for n in names}, "CODECARBON": shared.CODECARBON}


def fingerprint(items: list) -> str:
    """Hash of everything that defines a trial. A plan refuses to resume if it changes."""
    blob = json.dumps({"settings": frozen_settings(), "items": items}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()
