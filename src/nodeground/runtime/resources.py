"""Execution resource measurement helpers."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

_MEASUREMENT_STATE = threading.local()


def _measurement_stacks() -> dict[str, list[dict[str, int]]]:
    stacks = getattr(_MEASUREMENT_STATE, "stacks", None)
    if stacks is None:
        stacks = {}
        _MEASUREMENT_STATE.stacks = stacks
    return stacks


@dataclass(frozen=True)
class ResourceMetrics:
    """Compact execution resource summary."""

    wall_time_sec: float = 0.0
    gpu_peak_allocated_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_time_sec": float(self.wall_time_sec),
            "gpu_peak_allocated_bytes": int(self.gpu_peak_allocated_bytes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> ResourceMetrics:
        payload = payload or {}
        return cls(
            wall_time_sec=float(payload.get("wall_time_sec", 0.0) or 0.0),
            gpu_peak_allocated_bytes=int(payload.get("gpu_peak_allocated_bytes", 0) or 0),
        )


def add_resource_metrics(lhs: ResourceMetrics, rhs: ResourceMetrics) -> ResourceMetrics:
    return ResourceMetrics(
        wall_time_sec=float(lhs.wall_time_sec) + float(rhs.wall_time_sec),
        gpu_peak_allocated_bytes=max(int(lhs.gpu_peak_allocated_bytes), int(rhs.gpu_peak_allocated_bytes)),
    )


def _normalize_device(device: Any) -> torch.device:
    normalized = torch.device("cpu" if device is None else device)
    if normalized.type == "cuda" and normalized.index is None and torch.cuda.is_available():
        normalized = torch.device("cuda", torch.cuda.current_device())
    return normalized


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _reset_gpu_peaks(device: torch.device) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    torch.cuda.reset_peak_memory_stats(device)


def _read_gpu_peak_allocated(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.max_memory_allocated(device))


def measure_execution(
    fn: Callable[[], Any],
    *,
    device: Any = None,
) -> tuple[Any, ResourceMetrics]:
    """Run a callable and capture wall time and CUDA peak allocated memory."""

    norm_device = _normalize_device(device)
    _synchronize(norm_device)
    stack: list[dict[str, int]] = []
    frame = {"peak": 0}
    if norm_device.type == "cuda" and torch.cuda.is_available():
        stack = _measurement_stacks().setdefault(str(norm_device), [])
        current_peak = _read_gpu_peak_allocated(norm_device)
        for parent in stack:
            parent["peak"] = max(int(parent["peak"]), int(current_peak))
        stack.append(frame)
    _reset_gpu_peaks(norm_device)
    t0 = time.perf_counter()
    try:
        result = fn()
        _synchronize(norm_device)
        elapsed = time.perf_counter() - t0
        peak_allocated = _read_gpu_peak_allocated(norm_device)
        frame["peak"] = max(int(frame["peak"]), int(peak_allocated))
    finally:
        if stack:
            if stack[-1] is frame:
                stack.pop()
            else:
                stack.remove(frame)
            for parent in stack:
                parent["peak"] = max(int(parent["peak"]), int(frame["peak"]))
    metrics = ResourceMetrics(
        wall_time_sec=float(elapsed),
        gpu_peak_allocated_bytes=int(frame["peak"]),
    )
    return result, metrics


__all__ = [
    "ResourceMetrics",
    "add_resource_metrics",
    "measure_execution",
]
