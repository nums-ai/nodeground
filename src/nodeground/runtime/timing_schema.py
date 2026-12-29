"""Canonical persisted NodeGround timings; generic resource timers stay separate."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

RESULT_SCHEMA_VERSION = "nodeground.result.v1"


def _seconds(value: Any) -> float | None:
    return None if value is None else float(value)


def timing_fields(
    *, fit_seconds: float | None = None, prediction_seconds: float | None = None
) -> dict[str, float | None]:
    """Serialize observed phase times, retaining zero and unknown distinctly."""
    fit = _seconds(fit_seconds)
    prediction = _seconds(prediction_seconds)
    return {
        "fit_seconds": fit,
        "prediction_seconds": prediction,
        "workflow_seconds": None if fit is None or prediction is None else fit + prediction,
    }


def _timed_block(block: Mapping[str, Any] | None) -> dict[str, Any]:
    result = dict(block or {})
    result.update(
        timing_fields(
            fit_seconds=result.get("fit_seconds"),
            prediction_seconds=result.get("prediction_seconds"),
        )
    )
    return result


def _serialize_runtime_summary(
    summary: Mapping[str, Any] | None,
    *,
    fit_seconds: float | None,
    prediction_seconds: float | None,
    fit_peak_memory: int | None = None,
    prediction_peak_memory: int | None = None,
) -> dict[str, Any]:
    payload = deepcopy(dict(summary or {}))
    default = _timed_block(payload.get("default"))
    hp_tuned = dict(payload.get("hp_tuned", {}) or {})
    selected = dict(hp_tuned.get("selected", {}) or {})
    selected.update(timing_fields(fit_seconds=fit_seconds, prediction_seconds=prediction_seconds))
    if fit_peak_memory is not None:
        selected["peak_gpu_memory_train"] = int(fit_peak_memory)
    if prediction_peak_memory is not None:
        selected["peak_gpu_memory_inference"] = int(prediction_peak_memory)
    hp_tuned["selected"] = selected
    payload["schema_version"] = RESULT_SCHEMA_VERSION
    payload["default"] = default
    payload["hp_tuned"] = hp_tuned
    return payload


def finalize_fit_summary(
    summary: Mapping[str, Any] | None, *, fit_seconds: float,
    fit_peak_memory: int | None = None,
) -> dict[str, Any]:
    """Persist completed fit observations before the selected prediction runs."""
    if fit_peak_memory is not None:
        tuned = dict((summary or {}).get("hp_tuned", {}) or {})
        selected = dict(tuned.get("selected", {}) or {})
        search = dict(tuned.get("search", {}) or {})
        fit_peak_memory = max(
            int(selected.get("peak_gpu_memory_train", 0) or 0),
            int(search.get("fit_stage_gpu_peak_allocated_bytes", 0) or 0),
            int(fit_peak_memory),
        )
    return _serialize_runtime_summary(
        summary, fit_seconds=fit_seconds, prediction_seconds=None,
        fit_peak_memory=fit_peak_memory,
    )


def finalize_runtime_result(
    summary: Mapping[str, Any] | None,
    *,
    fit_seconds: float,
    prediction_seconds: float,
    fit_peak_memory: int = 0,
    prediction_peak_memory: int = 0,
) -> dict[str, Any]:
    return _serialize_runtime_summary(
        summary,
        fit_seconds=fit_seconds,
        prediction_seconds=prediction_seconds,
        fit_peak_memory=fit_peak_memory,
        prediction_peak_memory=prediction_peak_memory,
    )


__all__ = [
    "RESULT_SCHEMA_VERSION",
    "finalize_fit_summary",
    "finalize_runtime_result",
    "timing_fields",
]
