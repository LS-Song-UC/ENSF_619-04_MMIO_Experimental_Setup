"""The few operations that differ between CUDA (target) and MPS (local smoke tests)."""

from __future__ import annotations

import platform
import subprocess

import torch

from . import config as cfg


def pick() -> str:
    """cfg.DEVICE on a CUDA machine, otherwise Apple's GPU (D22)."""
    if torch.cuda.is_available():
        return cfg.DEVICE
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("No usable GPU: needs CUDA, or MPS on an Apple Silicon Mac.")


def _sysctl(key: str) -> str:
    return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()


def cpu_name() -> str | None:
    return _sysctl("machdep.cpu.brand_string") if platform.system() == "Darwin" else None


def gpu_name(device: str | None = None) -> str:
    device = device or pick()
    return f"{cpu_name()} GPU" if device == "mps" else torch.cuda.get_device_name(device)


def synchronize(device: str) -> None:
    torch.mps.synchronize() if device == "mps" else torch.cuda.synchronize()


def reset_peak_memory(device: str) -> None:
    if device != "mps":
        torch.cuda.reset_peak_memory_stats()


def peak_memory_bytes(device: str) -> int:
    """MPS keeps no peak counter. Its driver pool is used instead: it includes
    cached blocks, so it reads high and tends to grow over a session."""
    return torch.mps.driver_allocated_memory() if device == "mps" else torch.cuda.max_memory_allocated()


def allocated_bytes(device: str) -> int:
    return torch.mps.current_allocated_memory() if device == "mps" else torch.cuda.memory_allocated()


def power_state() -> str | None:
    """Mac power source and energy mode: both can change GPU speed and draw."""
    if platform.system() != "Darwin":
        return None
    return subprocess.run("pmset -g batt | head -1; pmset -g | grep -i powermode", shell=True,
                          capture_output=True, text=True).stdout.strip()
