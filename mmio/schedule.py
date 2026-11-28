"""Formal randomized-block schedule, resume state, and config fingerprint.

Standard library only, so plans can be created and inspected on the client Mac.

A plan is written once to <run_dir>/plan.json and never regenerated: every later
session resumes from it. Each block shuffles the 16 conditions with a dedicated
order RNG; a separate generation RNG draws one seed per block (D17).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config as cfg

PLAN_FILE = "plan.json"
SESSIONS_DIR = "sessions"
FORMAL = "formal"


def config_fingerprint() -> str:
    """Hash of every frozen setting that defines a trial, plus stimulus hashes.

    Resuming a plan under a different fingerprint is refused: the change would
    alter the treatment partway through collection.
    """
    manifest = json.loads(cfg.STIMULUS_MANIFEST.read_text())
    frozen = {
        "system_prompt": cfg.SYSTEM_PROMPT,
        "typed_prompt": cfg.TYPED_PROMPT,
        "models": [cfg.QWEN_ID, cfg.JANUS_ID, cfg.QWEN_DTYPE, cfg.JANUS_DTYPE, cfg.QWEN_ATTN_IMPL],
        "qwen_content_order": list(cfg.QWEN_CONTENT_ORDER),
        "qwen_gen": cfg.QWEN_GEN,
        "janus_template": cfg.JANUS_TEMPLATE,
        "janus_gen": cfg.JANUS_GEN,
        "codecarbon": cfg.CODECARBON,
        "seed_stages": cfg.SEED_STAGES,
        "stimuli": [manifest["audio"]["sha256"], manifest["image"]["sha256"]],
    }
    blob = json.dumps(frozen, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class Slot:
    block: int
    position: int  # 1..16 within the block
    condition_id: int
    block_seed: int
    group_size: int


def make_plan(n_blocks: int = cfg.N_BLOCKS, order_seed: int = cfg.FORMAL_ORDER_SEED,
              generation_seed: int = cfg.FORMAL_GENERATION_SEED,
              group_size: int = cfg.GROUP_SIZE) -> dict:
    order_rng = random.Random(order_seed)
    gen_rng = random.Random(generation_seed)
    blocks = []
    for b in range(1, n_blocks + 1):
        order = list(range(1, 17))
        order_rng.shuffle(order)
        blocks.append({"block": b, "block_seed": gen_rng.randrange(2**31), "order": order})
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_blocks": n_blocks,
        "order_seed": order_seed,
        "generation_seed": generation_seed,
        "group_size": group_size,
        "config_fingerprint": config_fingerprint(),
        "checkpoints": None,  # pinned by the first formal session
        "software": None,  # pinned by the first formal session
        "blocks": blocks,
    }


def slots(plan: dict) -> list[Slot]:
    return [
        Slot(b["block"], pos, cid, b["block_seed"], plan["group_size"])
        for b in plan["blocks"]
        for pos, cid in enumerate(b["order"], start=1)
    ]


def save_plan(run_dir: Path, plan: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / PLAN_FILE).write_text(json.dumps(plan, indent=2) + "\n")


def load_plan(run_dir: Path) -> dict | None:
    p = run_dir / PLAN_FILE
    return json.loads(p.read_text()) if p.exists() else None


def load_rows(run_dir: Path, phase: str = FORMAL) -> list[dict]:
    """All attempt rows of a phase across every session of the run, in file order."""
    rows = []
    for f in sorted((run_dir / SESSIONS_DIR).glob("*/trials.csv")):
        with f.open(newline="") as fh:
            rows.extend(r for r in csv.DictReader(fh) if r["phase"] == phase)
    return rows


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1")


def is_success(row: dict) -> bool:
    """A slot is complete once one attempt finished with a valid GPU reading.

    Output quality does not matter here: incorrect outputs keep their energy.
    """
    return row.get("status") == "ok" and _truthy(row.get("telemetry_valid"))


@dataclass
class SlotState:
    slot: Slot
    attempts: list[str]
    state: str  # pending | retry | done | exhausted

    @property
    def last_attempt(self) -> str | None:
        return self.attempts[-1] if self.attempts else None


def slot_states(plan: dict, rows: list[dict], max_retries: int = cfg.MAX_RETRIES) -> list[SlotState]:
    by_slot: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        by_slot.setdefault((int(r["block"]), int(r["position"])), []).append(r)
    out = []
    for s in slots(plan):
        rs = by_slot.pop((s.block, s.position), [])
        for r in rs:
            if int(r["condition_id"]) != s.condition_id:
                raise RuntimeError(
                    f"attempt {r['attempt_id']} ran condition {r['condition_id']} in slot "
                    f"block {s.block} position {s.position}, but the plan says {s.condition_id}")
        ids = [r["attempt_id"] for r in rs]
        if any(is_success(r) for r in rs):
            state = "done"
        elif not rs:
            state = "pending"
        elif len(rs) > max_retries:
            state = "exhausted"
        else:
            state = "retry"
        out.append(SlotState(s, ids, state))
    if by_slot:
        raise RuntimeError(f"rows for slots not in the plan: {sorted(by_slot)}")
    return out


def progress(states: list[SlotState]) -> dict[str, int]:
    counts = {"done": 0, "pending": 0, "retry": 0, "exhausted": 0}
    for s in states:
        counts[s.state] += 1
    return counts
