"""Theatre-task energy runs: one block per item and repeat, 16 conditions + 3 controls in random order, resumable.

    python run_theatre.py --phase feasibility --run-dir runs/theatre_feasibility --dry-run
    python run_theatre.py --phase feasibility --run-dir runs/theatre_feasibility

feasibility  development items on the target GPU; checks the energy readings
formal       the formal items, three repeats each, in one job on one GPU
smoke        development items on any GPU; --skip leaves models out so a Mac can test the code

Rerun the same command to continue after a stop: finished requests are kept, failed ones retried.
"""
import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from mmio import config as shared
from mmio import schedule as sch
from mmio.conditions import check_design
from theatre import config as cfg
from theatre import records
from theatre.items import load_items

PINNED = ("torch", "cuda", "transformers", "diffusers", "peft", "accelerate", "codecarbon")
METER_TOLERANCE = 0.15


def make_plan(items, phase, requests=cfg.REQUEST_IDS) -> dict:
    order_rng, seed_rng = random.Random(cfg.ORDER_SEED), random.Random(cfg.GENERATION_SEED)
    blocks = []
    for b, (rep, it) in enumerate(((r, i) for r in range(1, cfg.N_REPEATS[phase] + 1) for i in items), 1):
        order = list(requests)
        order_rng.shuffle(order)
        blocks.append({"block": b, "item": it["id"], "repeat": rep, "block_seed": seed_rng.randrange(2**31), "order": order})
    return {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": phase,
            "n_blocks": len(blocks), "order_seed": cfg.ORDER_SEED, "generation_seed": cfg.GENERATION_SEED,
            "group_size": 1, "config_fingerprint": records.fingerprint(items), "software": None, "blocks": blocks}


def check_gpu(phase) -> None:
    import torch
    if phase == "smoke":
        return
    if not torch.cuda.is_available():
        sys.exit(f"{phase} runs need an {cfg.GPU_NAME}; torch sees no CUDA GPU.")
    p = torch.cuda.get_device_properties(0)
    if cfg.GPU_NAME not in p.name or p.total_memory < cfg.MIN_GPU_BYTES:
        sys.exit(f"{phase} runs need a whole 80 GB {cfg.GPU_NAME}; this is {p.name}, {p.total_memory / 1e9:.0f} GB.")


def check_meter(idle, phase) -> None:
    """Stop before collecting anything if CodeCarbon and the GPU's own counter disagree while idle."""
    if phase == "smoke":
        return
    cc, nvml = idle["gpu_Wh"], idle["nvml_gpu_Wh"]
    if not cc or not nvml or abs(cc / nvml - 1) > METER_TOLERANCE:
        sys.exit(f"Energy meters disagree while idle: CodeCarbon {cc} Wh, GPU counter {nvml} Wh. Nothing was collected.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["feasibility", "formal", "smoke"], required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and progress; no GPU needed")
    ap.add_argument("--max-items", type=int, help="smoke only: use the first N items")
    ap.add_argument("--requests", type=int, nargs="+", help="smoke only: request ids to run")
    ap.add_argument("--skip", nargs="+", choices=["listener", "flux"], default=[], help="smoke only: models to leave out")
    ap.add_argument("--idle-s", type=float, default=10.0)
    ap.add_argument("--accept-software-change", action="store_true")
    a = ap.parse_args()
    if a.phase != "smoke" and (a.max_items or a.requests or a.skip):
        sys.exit("--max-items, --requests and --skip are for smoke tests only.")
    check_design()

    items = load_items("formal" if a.phase == "formal" else "dev")[:a.max_items]
    by_id = {i["id"]: i for i in items}
    plan = sch.load_plan(a.run_dir)
    if plan is None:
        plan = make_plan(items, a.phase, a.requests or cfg.REQUEST_IDS)
        sch.save_plan(a.run_dir, plan)
    if plan["phase"] != a.phase:
        sys.exit(f"{a.run_dir} holds a {plan['phase']} plan. Use another --run-dir.")
    if plan["config_fingerprint"] != records.fingerprint(items):
        sys.exit("Settings or stimuli changed since this plan was made. Use a new --run-dir.")
    item_of = {b["block"]: by_id[b["item"]] for b in plan["blocks"]}
    repeat_of = {b["block"]: b.get("repeat", 1) for b in plan["blocks"]}

    def states():
        return sch.slot_states(plan, sch.load_rows(a.run_dir, a.phase), shared.MAX_RETRIES)

    todo = [s for s in states() if s.state in ("pending", "retry")]
    for b in plan["blocks"]:
        print(f"block {b['block']} {b['item']:10} {' '.join(map(str, b['order']))}")
    print("progress:", sch.progress(states()), flush=True)
    if a.dry_run or not todo:
        return 0

    check_gpu(a.phase)
    from theatre.pipeline import Session, resolve
    s = Session(a.run_dir / sch.SESSIONS_DIR, items, a.skip)
    try:
        m = s.manifest
        sw = {k: m["software"].get(k) for k in PINNED}
        if plan["software"] is None:
            plan["software"] = sw
        elif plan["software"] != sw:
            if not a.accept_software_change:
                sys.exit(f"Package versions changed: planned {plan['software']}, now {sw}.")
            plan.setdefault("software_changes", []).append({"session": s.session_id, "now": sw})
        sch.save_plan(a.run_dir, plan)
        hw = m["hardware"]["meter"]
        print(f"session {s.session_id}\nGPU {hw['torch_device_name']}  models {m['gpu_mem_after_load_GB']} GB  "
              f"load {m['load_s']}", flush=True)
        s.warmup(items[0])
        idle = s.idle_baseline(a.idle_s)
        print(f"idle: {idle['mean_gpu_W'] or float('nan'):.1f} W", flush=True)
        hw = m["hardware"]["meter"]
        print(f"meter match: nvml={hw.get('device_match_torch_nvml')} codecarbon={hw.get('device_match_codecarbon')} "
              f"{hw.get('codecarbon_hardware')}", flush=True)
        check_meter(idle, a.phase)

        failures = 0
        for st in todo:
            slot, retry_of, tries = st.slot, st.last_attempt, len(st.attempts)
            if not s.can_run(slot.condition_id):
                continue
            while True:
                r = s.run_request(item_of[slot.block], slot.condition_id, phase=a.phase, block=slot.block,
                                  position=slot.position, block_seed=slot.block_seed, order_seed=plan["order_seed"],
                                  retry_of=retry_of, repeat=repeat_of[slot.block])
                tries += 1
                ok = sch.is_success(r)
                mode, cond = resolve(slot.condition_id)
                g = r["group_size"]  # shown per request
                stages = " ".join(f"{k}={r[k + '_Wh'] / g:.4f}" for k in ("listener", "qwen", "flux") if r.get(k + "_Wh"))
                print(f"b{slot.block} p{slot.position:<2} r{slot.condition_id:<2} {mode:7} {cond.label():24} {r['status']:5} x{g:<2} "
                      f"{r['elapsed_s'] / g:6.2f} s {(r['gpu_Wh'] or float('nan')) / g:.4f} Wh [{stages}] {r['auto_answer']}: "
                      f"{r['answer'] or r['error']!r}", flush=True)
                failures = 0 if ok else failures + 1
                if failures >= shared.MAX_CONSECUTIVE_ERRORS:
                    sys.exit(f"{failures} failed attempts in a row; stopping. Check error.txt, then rerun to resume.")
                if ok or tries > shared.MAX_RETRIES:
                    break
                retry_of = r["attempt_id"]
    except KeyboardInterrupt as e:
        print("stopped early:", e or "interrupted", "- rerun the same command to continue")
        return 130
    finally:
        s.close()
        print("progress:", sch.progress(states()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
