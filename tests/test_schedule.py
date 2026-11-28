"""Schedule, resume-state and condition-mapping tests (no GPU needed)."""

import pytest

from mmio import records
from mmio import schedule as sch
from mmio.conditions import ALL_CONDITIONS, check_design


def test_design_has_16_unique_conditions():
    check_design()
    assert len({c.id for c in ALL_CONDITIONS}) == 16


def test_plan_blocks_are_complete_permutations():
    plan = sch.make_plan()
    assert len(plan["blocks"]) == 5
    for b in plan["blocks"]:
        assert sorted(b["order"]) == list(range(1, 17))
    assert len({tuple(b["order"]) for b in plan["blocks"]}) == 5  # independently shuffled
    assert len({b["block_seed"] for b in plan["blocks"]}) == 5
    assert len(sch.slots(plan)) == 80


def test_plan_is_reproducible_from_seeds():
    a, b = sch.make_plan(), sch.make_plan()
    assert a["blocks"] == b["blocks"]
    c = sch.make_plan(order_seed=1)
    assert [x["order"] for x in c["blocks"]] != [x["order"] for x in a["blocks"]]
    # order and generation RNGs are separate: changing one leaves the other alone
    assert [x["block_seed"] for x in c["blocks"]] == [x["block_seed"] for x in a["blocks"]]


def _row(slot, aid, status="ok", valid=True, retry_of=None):
    return {"phase": "formal", "session_id": "s1", "attempt_id": aid, "retry_of": retry_of,
            "block": slot.block, "position": slot.position, "group_size": 1,
            "condition_id": slot.condition_id, "status": status, "telemetry_valid": valid}


def _write(tmp_path, rows):
    path = tmp_path / sch.SESSIONS_DIR / "s1" / "trials.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    for r in rows:
        records.append_row(path, r)


def test_slot_states_through_csv(tmp_path):
    plan = sch.make_plan()
    s = sch.slots(plan)
    _write(tmp_path, [
        _row(s[0], "a1"),                                     # done
        _row(s[1], "a2", status="error"),                     # retry
        _row(s[2], "a3", valid=False),                        # retry (telemetry)
        _row(s[3], "a4", status="error"),                     # 3 failures -> exhausted
        _row(s[3], "a5", status="error", retry_of="a4"),
        _row(s[3], "a6", status="interrupted", retry_of="a5"),
        _row(s[4], "a7", status="error"),                     # failed then succeeded
        _row(s[4], "a8", retry_of="a7"),
    ])
    states = sch.slot_states(plan, sch.load_rows(tmp_path), max_retries=2)
    got = [st.state for st in states[:6]]
    assert got == ["done", "retry", "retry", "exhausted", "done", "pending"]
    assert states[1].last_attempt == "a2"
    assert sch.progress(states) == {"done": 2, "pending": 75, "retry": 2, "exhausted": 1}


def test_condition_mismatch_is_refused(tmp_path):
    plan = sch.make_plan()
    s0 = sch.slots(plan)[0]
    wrong = sch.Slot(s0.block, s0.position, s0.condition_id % 16 + 1, s0.block_seed, 1)
    _write(tmp_path, [_row(wrong, "a1")])
    with pytest.raises(RuntimeError, match="plan says"):
        sch.slot_states(plan, sch.load_rows(tmp_path))


def test_other_phases_are_ignored(tmp_path):
    plan = sch.make_plan()
    r = _row(sch.slots(plan)[0], "a1")
    r["phase"] = "feasibility"
    _write(tmp_path, [r])
    assert sch.load_rows(tmp_path) == []


def test_fingerprint_is_stable():
    assert sch.config_fingerprint() == sch.config_fingerprint()
    assert sch.make_plan()["config_fingerprint"] == sch.config_fingerprint()
