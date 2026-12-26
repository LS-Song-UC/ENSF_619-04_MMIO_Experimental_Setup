"""Collection safeguards, with the GPU stack stubbed out (no GPU needed)."""

import sys
import types

import pytest

import run_formal
from mmio import config as cfg
from mmio import schedule as sch


@pytest.fixture
def metering(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "pynvml", types.ModuleType("pynvml"))
    monkeypatch.delitem(sys.modules, "mmio.metering", raising=False)
    import mmio.metering as m
    yield m
    sys.modules.pop("mmio.metering", None)


def test_meter_follows_torch_uuid_not_index(metering):
    assert metering.resolve_nvml_index("GPU-b", ["GPU-a", "GPU-b"]) == 1


def test_meter_refuses_unknown_or_ambiguous_gpu(metering):
    with pytest.raises(RuntimeError, match="NVML lists"):
        metering.resolve_nvml_index("MIG-x", ["GPU-a"])
    with pytest.raises(RuntimeError, match="cannot tell"):
        metering.resolve_nvml_index(None, ["GPU-a", "GPU-b"])
    assert metering.resolve_nvml_index(None, ["GPU-a"]) == 0


phases = set()  # phase labels the fake session was asked to record


def _run_formal(monkeypatch, tmp_path, valid):
    """Run the real collection loop; valid(n) says whether attempt n has a reading."""
    calls = []
    phases.clear()

    class FakeSession:
        session_id = "s"
        manifest = {"software": {}, "checkpoints": {"qwen": {"sha": "q"}, "janus": {"sha": "j"}}}

        @classmethod
        def create(cls, *a, **k):
            return cls()

        def warmup(self, reps):
            pass

        def close(self):
            pass

        def run_request(self, condition_id, **k):
            calls.append((k["block"], k["position"]))
            phases.add(k["phase"])
            ok = valid(len(calls))
            return {"attempt_id": f"a{len(calls)}", "status": "ok", "telemetry_valid": ok,
                    "gpu_Wh": 0.1 if ok else None}

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "A100")
    pipeline = types.ModuleType("mmio.pipeline")
    pipeline.Session = FakeSession
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "mmio.pipeline", pipeline)
    monkeypatch.setattr(sys, "argv", ["run_formal.py", "--run-dir", str(tmp_path), "--idle-s", "0"])
    return calls


def test_broken_meter_stops_the_run(monkeypatch, tmp_path):
    calls = _run_formal(monkeypatch, tmp_path, valid=lambda n: False)
    with pytest.raises(SystemExit, match="invalid GPU readings"):
        run_formal.main()
    assert len(calls) == cfg.MAX_CONSECUTIVE_ERRORS


def test_single_bad_reading_is_retried_and_run_continues(monkeypatch, tmp_path):
    calls = _run_formal(monkeypatch, tmp_path, valid=lambda n: n != 2)
    assert run_formal.main() == 0
    assert len(calls) == len(sch.slots(sch.make_plan())) + 1
    assert calls[1] == calls[2]


def test_smoke_pilot_is_labelled_and_kept_apart_from_formal(monkeypatch, tmp_path):
    calls = _run_formal(monkeypatch, tmp_path, valid=lambda n: True)
    sys.modules["torch"].cuda.is_available = lambda: False  # e.g. a Mac
    with pytest.raises(SystemExit, match="requires an A100"):
        run_formal.main()
    assert not calls
    (tmp_path / sch.PLAN_FILE).unlink()
    argv = list(sys.argv)
    monkeypatch.setattr(sys, "argv", argv + ["--phase", "smoke"])
    assert run_formal.main() == 0
    assert len(calls) == 80 and phases == {"smoke"}
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="holds a smoke plan"):
        run_formal.main()
