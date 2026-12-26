"""Formal collection: 5 randomized complete blocks x 16 conditions, resumable.

    python run_formal.py --run-dir /content/drive/MyDrive/mmio_runs/formal --dry-run
    python run_formal.py --run-dir /content/drive/MyDrive/mmio_runs/formal

The first call writes <run-dir>/plan.json from the frozen seeds in mmio/config.py.
Each later call (e.g. after a Colab disconnect) starts a new session under
<run-dir>/sessions/, warms up again, and continues with the first unfinished
slot in plan order. A slot is finished when one attempt completes with a valid
GPU reading. Failed attempts stay in the records, and retries link to them through
retry_of. --phase smoke runs the same schedule as a pilot on any GPU, including a
Mac; its rows are labelled smoke and are never formal data. --dry-run prints the plan and progress without touching the GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mmio import config as cfg
from mmio import schedule as sch
from mmio.conditions import Condition, check_design

PINNED_SOFTWARE = ("torch", "cuda", "transformers", "codecarbon", "janus", "accelerate")


def print_plan(plan: dict, states: list[sch.SlotState]) -> None:
    by_block: dict[int, list[sch.SlotState]] = {}
    for st in states:
        by_block.setdefault(st.slot.block, []).append(st)
    mark = {"done": "✓", "pending": "·", "retry": "r", "exhausted": "✗"}
    print(f"plan: {plan['n_blocks']} blocks, order_seed={plan['order_seed']}, "
          f"generation_seed={plan['generation_seed']}, group_size={plan['group_size']}")
    for b, sts in by_block.items():
        cells = " ".join(f"{st.slot.condition_id:>2}{mark[st.state]}" for st in sts)
        print(f"  block {b} (seed {sts[0].slot.block_seed:>10}): {cells}")
    print("progress:", sch.progress(states), " legend: ✓ done · pending r retry ✗ exhausted")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--phase", choices=[sch.FORMAL, "smoke"], default=sch.FORMAL,
                    help="'smoke' pilots the schedule on a non-target GPU; needs its own --run-dir")
    ap.add_argument("--max-retries", type=int, default=cfg.MAX_RETRIES)
    ap.add_argument("--warmup-reps", type=int, default=1)
    ap.add_argument("--idle-s", type=float, default=10.0)
    ap.add_argument("--accept-software-change", action="store_true",
                    help="continue although pinned package versions differ (recorded in plan.json)")
    args = ap.parse_args()
    check_design()

    plan = sch.load_plan(args.run_dir)
    if plan is None:
        plan = {**sch.make_plan(), "phase": args.phase}
        sch.save_plan(args.run_dir, plan)
        print(f"created {args.run_dir / sch.PLAN_FILE}")
    elif plan["config_fingerprint"] != sch.config_fingerprint():
        sys.exit("Frozen settings or stimuli changed since this plan was created "
                 "(config fingerprint mismatch). Start a new --run-dir instead.")

    if plan.get("phase", sch.FORMAL) != args.phase:
        sys.exit(f"{args.run_dir} holds a {plan.get('phase', sch.FORMAL)} plan, not {args.phase}. "
                 "Use a separate --run-dir.")

    states = sch.slot_states(plan, sch.load_rows(args.run_dir, args.phase), args.max_retries)
    print_plan(plan, states)
    todo = [st for st in states if st.state in ("pending", "retry")]
    if args.dry_run or not todo:
        if not todo:
            print("nothing left to run.")
        return 0
    if plan["group_size"] != 1:
        raise NotImplementedError("grouped windows (GROUP_SIZE > 1) are not implemented yet")

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA device"
    if args.phase == sch.FORMAL and cfg.FORMAL_GPU_SUBSTRING not in gpu:
        sys.exit(f"Formal collection requires an {cfg.FORMAL_GPU_SUBSTRING}; this runtime has: {gpu}")

    from mmio.pipeline import Session

    ck = plan["checkpoints"] or {}
    s = Session.create(args.run_dir / sch.SESSIONS_DIR,
                       qwen_revision=ck.get("qwen", "main"), janus_revision=ck.get("janus", "main"))
    try:
        sw = {k: s.manifest["software"].get(k) for k in PINNED_SOFTWARE}
        sw["janus_source"] = s.manifest["software"].get("janus_source")
        if plan["checkpoints"] is None:
            plan["checkpoints"] = {k: s.manifest["checkpoints"][k]["sha"] for k in ("qwen", "janus")}
            plan["software"] = sw
            sch.save_plan(args.run_dir, plan)
            print("pinned checkpoints and software versions in plan.json")
        elif sw != plan["software"]:
            diff = {k: (plan["software"].get(k), sw.get(k)) for k in sw if sw.get(k) != plan["software"].get(k)}
            if not args.accept_software_change:
                sys.exit(f"Software differs from the pinned versions: {diff}. Reinstall the pinned "
                         "versions, or rerun with --accept-software-change (recorded).")
            plan.setdefault("software_changes", []).append({"session_id": s.session_id, "diff": diff})
            sch.save_plan(args.run_dir, plan)

        print(f"session {s.session_id}: warm-up x{args.warmup_reps}")
        s.warmup(reps=args.warmup_reps)
        if args.idle_s > 0:
            idle = s.idle_baseline(args.idle_s)
            print(f"idle baseline: mean {idle['mean_gpu_W'] or float('nan'):.1f} W")

        consecutive_failures = 0  # errors or invalid GPU readings
        for st in todo:
            slot, retry_of = st.slot, st.last_attempt
            n_prior = len(st.attempts)
            while True:
                r = s.run_request(slot.condition_id, phase=args.phase, block=slot.block,
                                  position=slot.position, block_seed=slot.block_seed,
                                  order_seed=plan["order_seed"], retry_of=retry_of)
                n_prior += 1
                ok = sch.is_success(r)
                gpu_wh = r["gpu_Wh"]
                print(f"b{slot.block} p{slot.position:>2} c{slot.condition_id:>2} "
                      f"{Condition.from_id(slot.condition_id).label():<22} {r['status']:<6} "
                      f"valid={r['telemetry_valid']!s:<5} "
                      f"{'' if gpu_wh is None else f'{gpu_wh:.5f} Wh'}"
                      f"{'' if retry_of is None else f'  (retry of {retry_of})'}")
                consecutive_failures = 0 if ok else consecutive_failures + 1
                if consecutive_failures >= cfg.MAX_CONSECUTIVE_ERRORS:
                    sys.exit(f"{consecutive_failures} consecutive failed attempts (errors or invalid "
                             "GPU readings); stopping. Restart the runtime and rerun this command "
                             "to resume.")
                if ok or n_prior > args.max_retries:
                    break
                retry_of = r["attempt_id"]

        states = sch.slot_states(plan, sch.load_rows(args.run_dir, args.phase), args.max_retries)
        print_plan(plan, states)
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
