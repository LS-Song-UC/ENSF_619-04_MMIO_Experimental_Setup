"""Write a SYNTHETIC trials.csv in the exact record schema, for building the analysis.

    python make_synthetic.py                 # -> runs/synthetic/sessions/synthetic-0001/
    python analyze.py runs/synthetic

Every row has phase=synthetic and every figure made from it is watermarked. The
numbers come from the hand-set model below, NOT from measurement. They are
plausible orders of magnitude for a 3B omni model plus a 1B image generator on
an A100, chosen only so tables and figures have realistic shape. The model is
additive by construction, apart from answer-length differences between input
sets, so it cannot show the interaction effects that real data might.

The schedule is the real formal plan (same seeds). One telemetry failure with a
linked retry is included to exercise the retry path.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from mmio import config as cfg
from mmio import records
from mmio import schedule as sch
from mmio.conditions import Condition

P_IDLE = 60.0  # W, idle floor included in gross readings
STAGES = {  # name: (seconds, watts) at nominal settings
    "prefill": (0.06, 250.0),
    "audio_encode": (0.05, 230.0),
    "vision_encode": (0.04, 230.0),
    "token": (0.028, 180.0),  # per written-answer token
    "talker_per_audio_s": (1.05, 170.0),  # speech tokens + waveform decoder per second of audio
    "janus": (10.5, 210.0),  # 576 image tokens with CFG, plus VQ decode
}
TEXT_TOKENS = {"T": 11, "T+S": 11, "T+I": 12, "T+S+I": 13}  # greedy: fixed per input set
AUDIO_S_PER_TOKEN = 0.27
CPU_W, RAM_W = 42.5, 10.0
PASS_P = {"text": 0.98, "speech": 0.95, "image": 0.70}


def simulate(c: Condition, rng: random.Random, drift: float) -> dict:
    inp = "T" + "+S" * c.speech_in + "+I" * c.image_in
    tokens = TEXT_TOKENS[inp]
    parts = [("prefill", 1), ("token", tokens)]
    if c.speech_in:
        parts.append(("audio_encode", 1))
    if c.image_in:
        parts.append(("vision_encode", 1))
    audio_s = None
    if c.speech_out:
        audio_s = tokens * AUDIO_S_PER_TOKEN * rng.gauss(1, 0.04)
        parts.append(("talker_per_audio_s", audio_s))
    if c.image_out:
        parts.append(("janus", 1))
    t_total = e_total = t_janus = 0.0
    for name, mult in parts:
        sec, watt = STAGES[name]
        t = sec * mult * rng.gauss(1, 0.03)
        w = watt * rng.gauss(1, 0.02) * drift
        t_total += t
        e_total += t * w
        if name == "janus":
            t_janus = t
    t_total += 0.01  # sync and window overhead at idle draw
    e_total += 0.01 * P_IDLE
    gpu_Wh = e_total / 3600
    cpu_Wh, ram_Wh = CPU_W * t_total / 3600, RAM_W * t_total / 3600
    return {
        "elapsed_s": t_total, "gpu_Wh": gpu_Wh, "mean_gpu_W": 3600 * gpu_Wh / t_total,
        "cpu_Wh": cpu_Wh, "ram_Wh": ram_Wh, "combined_Wh": gpu_Wh + cpu_Wh + ram_Wh,
        "nvml_gpu_Wh": gpu_Wh * rng.gauss(1, 0.002), "cc_duration_s": t_total + 0.004,
        "t_qwen_s": t_total - t_janus, "t_janus_s": t_janus if c.image_out else None,
        "peak_gpu_mem_GB": 17.5 + 0.6 * c.speech_out + 1.2 * c.image_out,
        "input_tokens": 70 + 219 * c.speech_in + 256 * c.image_in,
        "text_tokens": tokens, "text_truncated": False,
        "text_answer": "The yellow cube is supporting the blue cylinder.",
        "audio_duration_s": audio_s,
        "image_w": 384 if c.image_out else None, "image_h": 384 if c.image_out else None,
    }


def verdicts(c: Condition, rng: random.Random) -> dict:
    v = records.initial_verdicts(c.flags(), {"text": True, "speech": True, "image": True})
    for mod in ("text", "speech", "image"):
        if v[f"verdict_{mod}"] == records.PENDING:
            ok = rng.random() < PASS_P[mod]
            v[f"verdict_{mod}"] = "pass" if ok else "fail"
            v[f"reason_{mod}"] = "synthetic draw"
    req = [v[f"verdict_{m}"] for m in ("text", "speech", "image") if v[f"verdict_{m}"] != records.NOT_REQUESTED]
    v["verdict_overall"] = "pass" if all(x == "pass" for x in req) else "fail"
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/synthetic"))
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    plan = sch.make_plan()
    session = "synthetic-0001"
    sess_dir = args.out / sch.SESSIONS_DIR / session
    sess_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sess_dir / "trials.csv"
    if csv_path.exists():
        csv_path.unlink()
    sch.save_plan(args.out, plan)

    rng = random.Random(args.seed)
    drift = {b["block"]: rng.gauss(1, 0.01) for b in plan["blocks"]}
    n = 0
    for slot in sch.slots(plan):
        c = Condition.from_id(slot.condition_id)
        fail_first = slot.block == 3 and slot.position == 5
        retry_of = None
        for attempt in range(2 if fail_first else 1):
            n += 1
            aid = f"{session}-a{n:03d}"
            m = simulate(c, rng, drift[slot.block])
            bad = fail_first and attempt == 0
            row = {
                "phase": "synthetic", "session_id": session, "attempt_id": aid,
                "retry_of": retry_of, "block": slot.block, "position": slot.position,
                "group_size": slot.group_size, "condition_id": c.id, **c.flags(),
                "order_seed": plan["order_seed"], "block_seed": slot.block_seed,
                "status": "ok", "telemetry_valid": not bad, **m,
                **verdicts(c, rng),
            }
            if bad:
                row.update(gpu_Wh=None, mean_gpu_W=None, error="synthetic telemetry failure")
            row["ab_scenario_gCO2e"] = row["combined_Wh"] / 1000 * cfg.AB_INTENSITY_G_PER_KWH
            records.append_row(csv_path, row)
            retry_of = aid
    print(f"wrote {n} synthetic attempts -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
