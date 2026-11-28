"""Trial-record schema and writers (standard library only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

PENDING = "pending"
NOT_REQUESTED = "not requested"

TRIAL_FIELDS = [
    # identity
    "phase", "session_id", "attempt_id", "retry_of", "block", "position", "group_size",
    "condition_id", "speech_in", "image_in", "speech_out", "image_out",
    "order_seed", "block_seed", "qwen_seed", "janus_seed",
    # completion
    "status", "error_stage", "error", "telemetry_valid",
    # energy and time (Wh; elapsed in s)
    "elapsed_s", "gpu_Wh", "mean_gpu_W", "cpu_Wh", "ram_Wh", "combined_Wh",
    "nvml_gpu_Wh", "cc_duration_s", "cc_emissions_kgCO2e", "ab_scenario_gCO2e",
    "t_qwen_s", "t_janus_s", "peak_gpu_mem_GB",
    # outputs
    "input_tokens", "text_tokens", "text_truncated", "text_answer",
    "text_path", "audio_path", "audio_duration_s", "image_path", "image_w", "image_h",
    "janus_prompt",
    # review (filled after the run)
    "verdict_text", "reason_text", "verdict_speech", "reason_speech",
    "verdict_image", "reason_image", "verdict_overall",
]


def initial_verdicts(flags: dict, have: dict) -> dict:
    """'pending' for produced outputs, 'not requested' for disabled ones,
    'fail' for requested outputs that are missing (protocol: missing fails)."""
    v = {}
    for mod, requested in (("text", True), ("speech", bool(flags["speech_out"])),
                           ("image", bool(flags["image_out"]))):
        if not requested:
            v[f"verdict_{mod}"], v[f"reason_{mod}"] = NOT_REQUESTED, ""
        elif have.get(mod):
            v[f"verdict_{mod}"], v[f"reason_{mod}"] = PENDING, ""
        else:
            v[f"verdict_{mod}"], v[f"reason_{mod}"] = "fail", "requested output missing"
    any_fail = any(v[f"verdict_{m}"] == "fail" for m in ("text", "speech", "image"))
    v["verdict_overall"] = "fail" if any_fail else PENDING
    return v


def append_row(path: Path, row: dict) -> None:
    unknown = set(row) - set(TRIAL_FIELDS)
    if unknown:
        raise KeyError(f"fields not in TRIAL_FIELDS: {sorted(unknown)}")
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in TRIAL_FIELDS})


def append_jsonl(path: Path, obj: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(obj) + "\n")


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
