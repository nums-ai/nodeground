"""Persist external-process CUDA peaks without requiring GPU execution."""

from copy import deepcopy

import pytest

from nodeground.runtime.timing_schema import finalize_fit_summary


@pytest.mark.parametrize(
    ("selected_peak", "child_peak", "parent_peak", "expected"),
    [(0, 2048, 0, 2048), (4096, 2048, 1024, 4096), (0, 2048, 8192, 8192)],
)
def test_fit_summary_preserves_external_search_peak(
    selected_peak, child_peak, parent_peak, expected,
):
    # GraphPFN/G2T-FM report inference in their child process during fit.
    # Its peak reaches the runtime through the completed search summary.
    summary = {
        "default": {"peak_gpu_memory_train": 0},
        "hp_tuned": {
            "selected": {"peak_gpu_memory_train": selected_peak},
            "search": {"fit_stage_gpu_peak_allocated_bytes": child_peak},
        },
    }
    original = deepcopy(summary)
    completed = finalize_fit_summary(
        summary, fit_seconds=12.5, fit_peak_memory=parent_peak,
    )

    selected = completed["hp_tuned"]["selected"]
    assert selected["peak_gpu_memory_train"] == expected
    assert selected["fit_seconds"] == 12.5
    assert selected["prediction_seconds"] is None
    assert completed["hp_tuned"]["search"]["fit_stage_gpu_peak_allocated_bytes"] == child_peak
    assert summary == original


def test_selected_prediction_preserves_child_peak_with_parent_measurement():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from nodeground.runtime.resources import ResourceMetrics
    from nodeground.runtime.runner import (
        _merge_selected_predict_summary,
        _resource_payload_with_predict_metadata,
    )

    parent = ResourceMetrics(wall_time_sec=3.0, gpu_peak_allocated_bytes=128)
    resource = _resource_payload_with_predict_metadata(
        parent, {"inference_gpu_peak_allocated_bytes": 4096},
    )
    merged = _merge_selected_predict_summary(
        {"hp_tuned": {"search": {"fit_stage_gpu_peak_allocated_bytes": 2048}}},
        metric_payload={},
        fit_resource=ResourceMetrics(wall_time_sec=12.5).to_dict(),
        predict_resource=resource,
    )

    selected = merged["hp_tuned"]["selected"]
    assert selected["peak_gpu_memory_train"] == 2048
    assert selected["peak_gpu_memory_inference"] == 4096
    assert selected["workflow_seconds"] == 15.5
    assert parent.gpu_peak_allocated_bytes == 128
