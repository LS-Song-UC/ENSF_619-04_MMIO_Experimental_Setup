"""Energy window: CodeCarbon task measurement plus an NVML counter cross-check.

CodeCarbon's GPU energy on Volta+ comes from NVML's cumulative energy counter.
We also read that counter directly around the same window so the primary
outcome (gross GPU Wh) has an independent check and raw telemetry is retained.

On a Mac (local smoke tests only) neither applies: AppleEnergyMeter reads the
chip's own energy counters instead (D22).
"""

from __future__ import annotations

import dataclasses
import math
import time

import torch

try:
    import pynvml
except ModuleNotFoundError:  # not installed on a Mac
    pynvml = None

from . import config as cfg


def _jsonable(v):
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return repr(v)


def _torch_uuid(torch_index: int) -> str | None:
    uuid = getattr(torch.cuda.get_device_properties(torch_index), "uuid", None)
    if uuid is None:
        return None
    uuid = str(uuid)
    return uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}"


def resolve_nvml_index(torch_uuid: str | None, nvml_uuids: list[str]) -> int:
    """NVML index of the GPU torch is using. Refuses rather than guess.

    CUDA_VISIBLE_DEVICES renumbers torch's devices but not NVML's, so on a shared
    node the same index can name another job's GPU (D21).
    """
    if torch_uuid is None:  # older torch: only unambiguous with a single GPU
        if len(nvml_uuids) == 1:
            return 0
        raise RuntimeError("this torch does not report a GPU UUID and NVML sees "
                           f"{len(nvml_uuids)} GPUs: cannot tell which one to meter")
    if torch_uuid not in nvml_uuids:
        raise RuntimeError(f"torch is using {torch_uuid}, but NVML lists {nvml_uuids}. "
                           "Request a full (non-MIG) GPU.")
    return nvml_uuids.index(torch_uuid)


class EnergyMeter:
    def __init__(self, torch_index: int = 0):
        import codecarbon
        from codecarbon import OfflineEmissionsTracker

        self.torch_index = torch_index
        pynvml.nvmlInit()
        uuids = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            u = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(i))
            uuids.append(u.decode() if isinstance(u, bytes) else u)
        # CodeCarbon numbers GPUs in NVML order too, so both meters use this index.
        self.nvml_index = resolve_nvml_index(_torch_uuid(torch_index), uuids)
        self.nvml_uuid = uuids[self.nvml_index]
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.nvml_index)
        self.codecarbon_version = codecarbon.__version__
        self.tracker_kwargs = dict(
            project_name="mmio_energy",
            gpu_ids=[self.nvml_index],
            save_to_file=False,
            log_level="warning",
            allow_multiple_runs=True,
            **cfg.CODECARBON,
        )
        self.tracker = OfflineEmissionsTracker(**self.tracker_kwargs)
        self._t0 = None
        self._e0_mJ = None
        self._task = None

    # -- device verification ------------------------------------------------

    def describe(self) -> dict:
        """Everything the session manifest needs about the meter and device."""
        h = self.handle
        nvml_uuid = self.nvml_uuid
        props = torch.cuda.get_device_properties(self.torch_index)
        torch_uuid = _torch_uuid(self.torch_index)
        cc_hw = [repr(x) for x in getattr(self.tracker, "_hardware", [])]
        torch_name = torch.cuda.get_device_name(self.torch_index)
        return {
            "telemetry_backend": "codecarbon OfflineEmissionsTracker task API "
            "+ NVML nvmlDeviceGetTotalEnergyConsumption cross-check",
            "codecarbon_version": self.codecarbon_version,
            "codecarbon_kwargs": {k: _jsonable(v) for k, v in self.tracker_kwargs.items()},
            "codecarbon_hardware": cc_hw,
            "nvml_driver": pynvml.nvmlSystemGetDriverVersion(),
            "nvml_gpu_name": pynvml.nvmlDeviceGetName(h),
            "nvml_gpu_uuid": nvml_uuid,
            "nvml_gpu_index": self.nvml_index,
            "nvml_vram_GB": round(pynvml.nvmlDeviceGetMemoryInfo(h).total / 1e9, 2),
            "nvml_power_limit_W": pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000,
            "torch_device_name": torch_name,
            "torch_device_uuid": torch_uuid,
            "torch_vram_GB": round(props.total_memory / 1e9, 2),
            # Same physical device for torch and NVML, and CodeCarbon lists a GPU
            # with that name. Inspect codecarbon_hardware by hand as well.
            "device_match_torch_nvml": (torch_uuid == nvml_uuid) if torch_uuid else None,
            "device_match_codecarbon": any(torch_name in s for s in cc_hw) if cc_hw else None,
        }

    def nvml_energy_mJ(self) -> int:
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)

    # -- window ---------------------------------------------------------------

    def start(self, name: str) -> None:
        """Open the window. Caller must torch.cuda.synchronize() first."""
        self._task = name
        self._e0_mJ = self.nvml_energy_mJ()
        self.tracker.start_task(name)
        self._t0 = time.perf_counter()

    def stop(self) -> dict:
        """Close the window. Caller must torch.cuda.synchronize() first.

        Returns raw telemetry; derived Wh fields are computed by derive().
        Never raises: a telemetry failure is returned as data.
        """
        t1 = time.perf_counter()
        raw = {"task": self._task, "elapsed_s": t1 - self._t0}
        try:
            ed = self.tracker.stop_task()
            raw["codecarbon"] = {k: _jsonable(v) for k, v in dataclasses.asdict(ed).items()}
        except Exception as e:  # noqa: BLE001 - keep the trial, flag telemetry
            raw["codecarbon"] = None
            raw["codecarbon_error"] = f"{type(e).__name__}: {e}"
        try:
            raw["nvml_energy_mJ_start"] = self._e0_mJ
            raw["nvml_energy_mJ_end"] = self.nvml_energy_mJ()
        except Exception as e:  # noqa: BLE001
            raw["nvml_error"] = f"{type(e).__name__}: {e}"
        self._task = self._t0 = self._e0_mJ = None
        return raw

    def close(self) -> None:
        try:
            self.tracker.stop()
        except Exception:  # noqa: BLE001 - task-only use may leave nothing to stop
            pass
        pynvml.nvmlShutdown()


class AppleEnergyMeter:
    """Same interface as EnergyMeter, on Apple Silicon's IOReport energy counters.

    CodeCarbon is not used: on a Mac it samples `sudo powermetrics` for about 1 s
    after the task has ended and multiplies that power by the task duration.
    """

    def __init__(self):
        from zeus_apple_silicon import AppleEnergyMonitor
        self.monitor = AppleEnergyMonitor()
        self._task = self._t0 = None

    def describe(self) -> dict:
        from . import device as dev
        return {
            "telemetry_backend": "Apple IOReport energy counters via zeus-apple-silicon "
            "(no CodeCarbon, no independent cross-check)",
            "torch_device_name": dev.gpu_name("mps"),
            "codecarbon_hardware": [],
        }

    def start(self, name: str) -> None:
        self._task = name
        self.monitor.begin_window(name)
        self._t0 = time.perf_counter()

    def stop(self) -> dict:
        """Never raises: a telemetry failure is returned as data."""
        raw = {"task": self._task, "elapsed_s": time.perf_counter() - self._t0}
        try:
            m = self.monitor.end_window(self._task)
            raw["apple_mJ"] = {k: getattr(m, f"{k}_mj") for k in
                               ("gpu", "gpu_sram", "cpu_total", "dram", "ane")}
        except Exception as e:  # noqa: BLE001 - keep the trial, flag telemetry
            raw["apple_mJ"] = None
            raw["apple_error"] = f"{type(e).__name__}: {e}"
        self._task = self._t0 = None
        return raw

    def close(self) -> None:
        pass


def make_meter(device: str):
    if device == "mps":
        return AppleEnergyMeter()
    return EnergyMeter(torch_index=torch.device(device).index or 0)


def derive(raw: dict) -> dict:
    """Map raw telemetry to the record's energy fields (Wh; kWh * 1000)."""
    elapsed = raw["elapsed_s"]
    cc = raw.get("codecarbon") or {}

    def wh(key):
        v = cc.get(key)
        return None if v is None else v * 1000.0

    gpu_Wh = wh("gpu_energy")
    cpu_Wh, ram_Wh, combined_Wh = wh("cpu_energy"), wh("ram_energy"), wh("energy_consumed")
    apple = raw.get("apple_mJ")
    if apple:
        gpu_Wh, cpu_Wh, ram_Wh = (None if apple[k] is None else apple[k] / 3.6e6
                                  for k in ("gpu", "cpu_total", "dram"))
        parts = [v for v in (gpu_Wh, cpu_Wh, ram_Wh) if v is not None]
        combined_Wh = sum(parts) if parts else None
    nvml_Wh = None
    if raw.get("nvml_energy_mJ_end") is not None:
        nvml_Wh = (raw["nvml_energy_mJ_end"] - raw["nvml_energy_mJ_start"]) / 3.6e6

    ab = None
    if cfg.AB_INTENSITY_G_PER_KWH is not None and combined_Wh is not None:
        ab = combined_Wh / 1000.0 * cfg.AB_INTENSITY_G_PER_KWH

    valid = gpu_Wh is not None and math.isfinite(gpu_Wh) and gpu_Wh > 0
    return {
        "elapsed_s": elapsed,
        "gpu_Wh": gpu_Wh,
        "mean_gpu_W": 3600.0 * gpu_Wh / elapsed if valid and elapsed > 0 else None,
        "cpu_Wh": cpu_Wh,
        "ram_Wh": ram_Wh,
        "combined_Wh": combined_Wh,
        "cc_duration_s": cc.get("duration"),
        "cc_emissions_kgCO2e": cc.get("emissions"),
        "ab_scenario_gCO2e": ab,
        "nvml_gpu_Wh": nvml_Wh,
        "telemetry_valid": valid,
    }
