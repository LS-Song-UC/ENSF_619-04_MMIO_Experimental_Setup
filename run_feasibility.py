"""Feasibility runs on the Colab A100: load, warm up, measure, report.

Default sequence (handoff doc): condition 16 once (fit, all paths, peak memory),
then condition 1 five times (meter resolution on the shortest path).

    python run_feasibility.py --out /content/drive/MyDrive/mmio_runs
    python run_feasibility.py --conditions all          # exercise all 16 paths once
    python run_feasibility.py --conditions 16 1 1 1 1 1 --idle-s 10

    python run_feasibility.py --phase smoke --conditions all   # code-path test on an L4 or a Mac

Every attempt is recorded with phase=feasibility (or smoke). Nothing here is formal data.
Feasibility refuses to run on a GPU other than the target; smoke runs anywhere.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from mmio.conditions import check_design


def parse_conditions(tokens: list[str]) -> list[int]:
    if tokens == ["all"]:
        return list(range(1, 17))
    ids = [int(t) for t in tokens]
    bad = [i for i in ids if not 1 <= i <= 16]
    if bad:
        raise SystemExit(f"invalid condition ids: {bad}")
    return ids


def fmt(v, spec=".4f"):
    return "—" if v in (None, "") else format(v, spec)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=["16", "1", "1", "1", "1", "1"])
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--block-seed", type=int, default=61900)
    ap.add_argument("--warmup-reps", type=int, default=1)
    ap.add_argument("--idle-s", type=float, default=10.0, help="0 to skip the idle baseline")
    ap.add_argument("--qwen-revision", default="main")
    ap.add_argument("--janus-revision", default="main")
    ap.add_argument("--phase", choices=["feasibility", "smoke"], default="feasibility",
                    help="'smoke' labels a code-path test on a non-target GPU (e.g. L4); "
                         "its readings are never deployment data")
    args = ap.parse_args()

    check_design()
    order = parse_conditions(args.conditions)

    from mmio import config as cfg
    from mmio import device as dev
    gpu = dev.gpu_name()
    if args.phase == "feasibility" and cfg.FORMAL_GPU_SUBSTRING not in gpu:
        sys.exit(f"Feasibility runs need the target {cfg.FORMAL_GPU_SUBSTRING}; this runtime has "
                 f"{gpu}. For a code-path test, rerun with --phase smoke.")

    from mmio.pipeline import Session  # heavy imports only after argument checks

    s = Session.create(args.out, qwen_revision=args.qwen_revision, janus_revision=args.janus_revision)
    try:
        meter = s.manifest["hardware"]["meter"]
        print(f"session {s.session_id} -> {s.out_dir}")
        print(f"meter: {meter['telemetry_backend']}")
        if s.device == "mps":
            print(f"GPU {meter['torch_device_name']}  power: {s.manifest['hardware']['power_state']!r}")
        else:
            print(f"GPU torch={meter['torch_device_name']} nvml={meter['nvml_gpu_name']} "
                  f"VRAM={meter['nvml_vram_GB']} GB  torch/nvml match={meter['device_match_torch_nvml']} "
                  f"codecarbon match={meter['device_match_codecarbon']}")
            print("codecarbon hardware:", meter["codecarbon_hardware"])
        print("placement:", {k: s.manifest["placement"][k]["devices"] for k in ("qwen", "janus")},
              f"mem after load {s.manifest['placement']['gpu_mem_after_load_GB']} GB")

        print(f"warm-up x{args.warmup_reps} (conditions 16, 1)...")
        s.warmup(reps=args.warmup_reps)
        if args.idle_s > 0:
            idle = s.idle_baseline(args.idle_s)
            print(f"idle baseline {args.idle_s:.0f}s: gpu {fmt(idle['gpu_Wh'])} Wh "
                  f"(nvml {fmt(idle['nvml_gpu_Wh'])}), mean {fmt(idle['mean_gpu_W'], '.1f')} W")

        rows = []
        hdr = f"{'pos':>3} {'cond':>4} {'status':<11} {'elapsed_s':>9} {'gpu_Wh':>9} {'nvml_Wh':>9} {'mean_W':>7} {'peakGB':>7}  text"
        print(hdr)
        for pos, cid in enumerate(order, start=1):
            r = s.run_request(cid, phase=args.phase, block=None, position=pos,
                              block_seed=args.block_seed)
            rows.append(r)
            print(f"{pos:>3} {cid:>4} {r['status']:<11} {fmt(r['elapsed_s'], '.3f'):>9} "
                  f"{fmt(r['gpu_Wh']):>9} {fmt(r['nvml_gpu_Wh']):>9} {fmt(r['mean_gpu_W'], '.1f'):>7} "
                  f"{fmt(r['peak_gpu_mem_GB'], '.2f'):>7}  {(r['text_answer'] or r['error'] or '')[:60]}")

        # Resolution check: spread of repeated readings per condition.
        print("\nper-condition summary (valid readings only)")
        for cid in sorted(set(order)):
            g = [r["gpu_Wh"] for r in rows if r["condition_id"] == cid and r["telemetry_valid"]]
            n = [r["nvml_gpu_Wh"] for r in rows if r["condition_id"] == cid and r["nvml_gpu_Wh"]]
            attempted = sum(r["condition_id"] == cid for r in rows)
            if not g:
                print(f"  cond {cid}: 0/{attempted} valid GPU readings")
                continue
            mean = statistics.fmean(g)
            cv = statistics.stdev(g) / mean if len(g) > 1 and mean else None
            ratio = statistics.fmean(n) / mean if n and mean else None
            print(f"  cond {cid}: n={len(g)}/{attempted} mean={mean:.5f} Wh "
                  f"range=[{min(g):.5f}, {max(g):.5f}] CV={fmt(cv, '.1%')} nvml/cc={fmt(ratio, '.3f')}")
        print(f"\nrecords: {s.out_dir / 'trials.csv'}")
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
