"""Theatre task: design, resume, safeguards and analysis, with the models stubbed out (no GPU needed)."""
import json
import sys
import types

import pytest

import run_theatre
from mmio import schedule as sch
from mmio.conditions import Condition
from theatre import analysis, records
from theatre import config as cfg
from theatre.items import grade_answer, score_parts

ALL_ITEMS = json.loads(cfg.ITEMS_FILE.read_text())["items"]
ITEMS = [i for i in ALL_ITEMS if i["set"] == "dev"]
IDLE = {"mean_gpu_W": 50.0, "gpu_Wh": 0.14, "nvml_gpu_Wh": 0.14}


def resolve(rid):
    mode, cid = cfg.CONTROLS.get(rid, ("main", rid))
    return mode, Condition.from_id(cid)


def test_items_are_pairs_whose_targets_differ():
    for scene in {i["scene"] for i in ALL_ITEMS}:
        a, b = [i for i in ALL_ITEMS if i["scene"] == scene]
        assert all(score_parts(i["target"], i) == {"auto_changed": "person" if i["stressed"] == i["person"][0] else "object",
                   "auto_follows_stress": 1, "auto_real_alternative": 1} for i in (a, b))
        assert a["line"] == b["line"] and a["image"] == b["image"]
        assert a["target"] != b["target"] and a["stressed"] != b["stressed"]


def test_every_block_holds_all_requests_once():
    plan = run_theatre.make_plan(ITEMS, "feasibility")
    assert [b["item"] for b in plan["blocks"]] == [i["id"] for i in ITEMS]
    assert all(sorted(b["order"]) == list(range(1, 20)) for b in plan["blocks"])
    assert plan["blocks"] == run_theatre.make_plan(ITEMS, "feasibility")["blocks"]


def test_formal_plan_repeats_every_item_with_new_seeds():
    plan = run_theatre.make_plan(ITEMS, "formal")
    ids = [i["id"] for i in ITEMS]
    assert [b["item"] for b in plan["blocks"]] == ids * 3
    assert len({b["block_seed"] for b in plan["blocks"]}) == len({tuple(b["order"]) for b in plan["blocks"]}) == 18


def test_formal_scenes_follow_their_rules():
    from theatre.formal_scenes import SCENES
    used = json.dumps([[i["person"], i["object"]] for i in ITEMS if i["set"] == "dev"])
    for s in SCENES.values():
        noun = s["what"][0].split()[1]
        assert not any(f'"{w}"' in used for w in s["who"]) and f' {noun}"' not in used
        assert s["what"][1].split()[0] not in ("red", "blue")
        assert all(f" {w}" in s["scene"] for w in (*s["who"], *s["what"]))


def test_repeats_are_averaged_before_items_are_compared():
    import pandas as pd
    o = pd.DataFrame({"condition_id": 1, "item": list("aaabbb"), "block": [1, 3, 5, 2, 4, 6],
                      "E_Wh": [1.0, 2.0, 3.0, 5.0, 6.0, 7.0]})
    got = analysis.per_item(o)
    assert got["E_Wh"].tolist() == [2.0, 6.0] and got["block"].tolist() == [1, 2]
    assert analysis.repeat_sd(o) == pytest.approx(1.0)


@pytest.mark.parametrize("answer, grade", [
    ("Give the pirate the green box.", "correct"), ('"give the pirate the green box"', "correct"),
    ("Unknown.", "unknown"), ("Give the chef the purple box.", "wrong")])
def test_grading(answer, grade):
    assert grade_answer(answer, "Give the pirate the green box.") == grade


@pytest.mark.parametrize("answer, changed, follows, real", [  # item: stress on "green" in "Give the chef the green box."
    ("Give the chef the purple box.", "object", 1, 1), ("Give the chef the red box.", "object", 1, 0),
    ("Give the pirate the green box.", "person", 0, 1), ("Give the waiter the green box.", "person", 0, 0),
    ("Give the green box to the pirate.", "person", 0, 1), ("Give the green box to the chef.", "none", 0, 0),
    ("Give the chef the box.", "dropped", 0, 0), ("Give the pirate the purple box.", "both", 0, 1),
    ("unknown.", "unknown", None, None), ("I am not sure what you mean.", "unclear", None, None)])
def test_scoring_by_part(answer, changed, follows, real):
    item = next(i for i in ITEMS if i["id"] == "t1_green")
    assert list(score_parts(answer, item).values()) == [changed, follows, real]


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run the real collection loop; valid(n) says whether attempt n gives an energy reading."""
    calls, state = [], {"valid": lambda n: True, "idle": IDLE, "gpu": ("NVIDIA A100 80GB PCIe", 85e9)}

    class FakeSession:
        session_id, manifest = "s", {"software": {}, "gpu_mem_after_load_GB": 0, "load_s": {},
                                     "hardware": {"meter": {"torch_device_name": "x"}}}

        def __init__(self, root, items, skip):
            self.f = root / "s1" / "trials.csv"
            self.f.parent.mkdir(parents=True, exist_ok=True)

        warmup = close = lambda self, *a: None

        def idle_baseline(self, s):
            return state["idle"]

        def can_run(self, rid):
            return True

        def run_request(self, item, rid, **k):
            calls.append((k["block"], k["position"]))
            ok, (mode, c) = state["valid"](len(calls)), resolve(rid)
            base = 0.1 + 0.02 * c.speech_in * (mode == "main") + 0.01 * c.image_in + 0.2 * c.speech_out + 0.3 * c.image_out
            right, g = c.speech_in and c.image_in, cfg.GROUP_SIZES.get(rid, 1)
            row = {**k, "session_id": "s", "attempt_id": f"a{len(calls)}", "group_size": g, "condition_id": rid,
                   "mode": mode, **c.flags(), "item": item["id"], "scene": item["scene"], "stressed": item["stressed"],
                   "status": "ok", "telemetry_valid": ok, "gpu_Wh": base * g if ok else None, "nvml_gpu_Wh": base * g,
                   "elapsed_s": 1.0 * g, "qwen_Wh": base * g, "answer": "x", "auto_follows_stress": int(right),
                   "auto_answer": "correct" if right else "wrong"}
            records.append_row(self.f, row)
            return {**row, "error": None}

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_properties=lambda i: types.SimpleNamespace(
        name=state["gpu"][0], total_memory=state["gpu"][1]))
    pipeline = types.ModuleType("theatre.pipeline")
    pipeline.Session, pipeline.resolve = FakeSession, resolve
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "theatre.pipeline", pipeline)
    monkeypatch.setattr(run_theatre, "load_items", lambda which: ITEMS)

    def go(phase="feasibility", **kw):
        state.update(kw)
        monkeypatch.setattr(sys, "argv", ["run_theatre.py", "--phase", phase, "--run-dir", str(tmp_path)])
        return run_theatre.main()
    go.calls, go.dir = calls, tmp_path
    return go


def test_full_run_then_nothing_left_to_do(run):
    assert run() == 0 and len(run.calls) == 114
    assert run() == 0 and len(run.calls) == 114


def test_stops_on_broken_meter_and_resumes_without_repeating(run):
    with pytest.raises(SystemExit, match="in a row"):
        run(valid=lambda n: n <= 10)
    done = run.calls[:10]
    assert len(run.calls) == 13
    assert run(valid=lambda n: True) == 0
    assert not set(done) & set(run.calls[13:])
    states = sch.slot_states(sch.load_plan(run.dir), sch.load_rows(run.dir, "feasibility"))
    assert sum(s.state == "exhausted" for s in states) == 1  # the slot that failed three times is not hidden


@pytest.mark.parametrize("gpu", [("NVIDIA A100-PCIE-40GB", 42e9), ("NVIDIA H100", 85e9)])
def test_refuses_wrong_gpu(run, gpu):
    with pytest.raises(SystemExit, match="80 GB A100"):
        run(gpu=gpu)
    assert not run.calls


def test_refuses_disagreeing_meters(run):
    with pytest.raises(SystemExit, match="disagree"):
        run(idle={**IDLE, "gpu_Wh": 0.05})
    assert not run.calls


def test_refuses_mixed_phases_and_changed_settings(run, monkeypatch):
    run()
    with pytest.raises(SystemExit, match="holds a feasibility plan"):
        run("smoke")
    monkeypatch.setattr(cfg, "RULE", "something else")
    with pytest.raises(SystemExit, match="changed since"):
        run()


def test_analysis_recovers_effects_and_keeps_controls_out(run):
    run()
    analysis.run(run.dir, run.dir / "out")
    import pandas as pd
    f = pd.read_csv(run.dir / "out/factor_effects.csv").set_index("factor")["mean_Wh"]
    assert f.to_dict() == pytest.approx({"speech_in": 0.02, "image_in": 0.01, "speech_out": 0.2, "image_out": 0.3})
    c = pd.read_csv(run.dir / "out/controls.csv").set_index("comparison")["mean_Wh"]
    assert c["E5 - E17"] == pytest.approx(0.02)
    t = pd.read_csv(run.dir / "out/requests.csv").set_index("request_id")
    assert t.loc[1, "group"] == 34 and t.loc[1, "mean_Wh"] == pytest.approx(0.1)
    assert t["mean_s"].tolist() == pytest.approx([1.0] * 19) and t["not_in_stages_Wh"].abs().max() < 1e-9
    assert t.loc[13, "stress_pairs"] == "3/3" and t.loc[9, "stress_pairs"] == "0/3"
    assert t.loc[13, "pairs_right"] == "3/3" and t.loc[5, "pairs_right"] == "0/3"
    assert "NOT RESULTS" in (run.dir / "out/report.md").read_text()
