"""Energy window: CodeCarbon task measurement plus an NVML counter cross-check.

CodeCarbon's GPU energy on Volta+ comes from NVML's cumulative energy counter.
We also read that counter directly around the same window so the primary
outcome (gross GPU Wh) has an independent check and raw telemetry is retained.
"""

from __future__ import annotations

import dataclasses
import math
import time

import pynvml
import torch

from . import config as cfg


def _jsonable(v):
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return repr(v)


class EnergyMeter:
    def __init__(self, gpu_index: int = 0):
        import codecarbon
        from codecarbon import OfflineEmissionsTracker

        self.gpu_index = gpu_index
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.codecarbon_version = codecarbon.__version__
        self.tracker_kwargs = dict(
            project_name="mmio_energy",
            gpu_ids=[gpu_index],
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
        nvml_uuid = pynvml.nvmlDeviceGetUUID(h)
        props = torch.cuda.get_device_properties(self.gpu_index)
        torch_uuid = getattr(props, "uuid", None)
        torch_uuid = f"GPU-{torch_uuid}" if torch_uuid is not None else None
        cc_hw = [repr(x) for x in getattr(self.tracker, "_hardware", [])]
        torch_name = torch.cuda.get_device_name(self.gpu_index)
        return {
            "telemetry_backend": "codecarbon OfflineEmissionsTracker task API "
            "+ NVML nvmlDeviceGetTotalEnergyConsumption cross-check",
            "codecarbon_version": self.codecarbon_version,
            "codecarbon_kwargs": {k: _jsonable(v) for k, v in self.tracker_kwargs.items()},
            "codecarbon_hardware": cc_hw,
            "nvml_driver": pynvml.nvmlSystemGetDriverVersion(),
            "nvml_gpu_name": pynvml.nvmlDeviceGetName(h),
            "nvml_gpu_uuid": nvml_uuid,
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


def derive(raw: dict) -> dict:
    """Map raw telemetry to the record's energy fields (Wh; kWh * 1000)."""
    elapsed = raw["elapsed_s"]
    cc = raw.get("codecarbon") or {}

    def wh(key):
        v = cc.get(key)
        return None if v is None else v * 1000.0

    gpu_Wh = wh("gpu_energy")
    combined_Wh = wh("energy_consumed")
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
        "cpu_Wh": wh("cpu_energy"),
        "ram_Wh": wh("ram_energy"),
        "combined_Wh": combined_Wh,
        "cc_duration_s": cc.get("duration"),
        "cc_emissions_kgCO2e": cc.get("emissions"),
        "ab_scenario_gCO2e": ab,
        "nvml_gpu_Wh": nvml_Wh,
        "telemetry_valid": valid,
    }
