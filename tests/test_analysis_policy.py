"""Matched-GCN effective costs stay separate from raw failures and unknowns."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nodeground import resources
from nodeground.analysis import leaderboard
from nodeground.models.registry import get_method_spec
from nodeground.protocol import analysis_policy, protocol
from nodeground.results import load_baseline, prepare_results


def test_release_contains_one_verified_analysis_policy():
    from nodeground.integrity import verify_reference
    from nodeground.paths import REFERENCE_ROOT

    manifest = verify_reference(("analysis-v1.json",))
    policy_files = {path.name for path in REFERENCE_ROOT.glob("analysis-v*.json")}
    policy_inputs = {name for name in manifest["files"] if name.startswith("analysis-v")}
    assert policy_files == policy_inputs == {"analysis-v1.json"}
    assert analysis_policy()["id"] == "nodeground.analysis.v1"


@pytest.fixture
def baseline():
    rows = []
    for number, config in enumerate(protocol()["reference_configuration_ids"]):
        family, method, variant = config.split("/")
        rows.append({
            "method": method, "family": family, "variant": variant,
            "display_name": get_method_spec(method).display_name,
            "dataset": "cora", "label_ratio": "50-25-25", "index": 0,
            "status": "ok", "accuracy_test": .7 + number / 1000,
            "macro_f1_test": .7, "cross_entropy_test": .5,
            "fit_seconds": 1., "prediction_seconds": 2., "workflow_seconds": 3.,
            "fit_gpu_memory_bytes": 128., "prediction_gpu_memory_bytes": 256.,
            "gpu_memory_applicable": True,
        })
    return pd.DataFrame(rows)


def prepared(baseline):
    return prepare_results(baseline=baseline, mode="lite", datasets=["cora"], ratios=["50-25-25"])


def test_failed_partial_measurement_is_preserved_with_paired_gcn_costs(baseline):
    mask = baseline.method.eq("gvt")
    baseline.loc[mask, ["accuracy_test", "prediction_seconds", "workflow_seconds"]] = np.nan
    baseline.loc[mask, "status"] = "runtime_failure"
    baseline.loc[mask, "fit_seconds"] = 17.
    result = prepared(baseline)
    row = result[result.method.eq("gvt")].iloc[0]
    assert row.observed_fit_seconds == 17.
    assert row.performance_imputed and pd.notna(row.effective_primary_score)
    assert row.cost_imputed and row.effective_fit_seconds == 1.
    assert row.effective_prediction_seconds == 2. and row.effective_workflow_seconds == 3.
    board = leaderboard(result).set_index("method")
    assert board.loc["gvt", "success_pct"] == 0
    assert board.pareto_eligible.all()
    assert board.loc["gvt", "cost_imputed_pct"] == 100
    assert board.loc["gvt", "resource_imputed_pct"] == 100


def test_historical_missing_peak_is_scoped_to_the_verified_release():
    raw = load_baseline()
    zero = raw[raw.method.eq("graphpfn") & raw.status.eq("ok")
               & raw.fit_gpu_memory_bytes.eq(0) & raw["index"].eq(0)].iloc[0]
    subset = raw[raw.dataset.eq(zero.dataset) & raw.label_ratio.eq(zero.label_ratio)
                 & raw["index"].eq(zero["index"])].copy()
    result = prepare_results(baseline=subset, mode="lite", datasets=[zero.dataset], ratios=[zero.label_ratio])
    row = result[result.method.eq("graphpfn")].iloc[0]
    assert row.observed_fit_gpu_memory_bytes == 0
    assert row.fit_memory_status == row.workflow_memory_status == "imputed"
    assert row.fit_memory_measurement_status == row.workflow_memory_measurement_status == "measurement_unavailable"
    fallback = result[result.method.eq("gcn") & result.variant.eq("default")].iloc[0]
    assert row.effective_fit_gpu_memory_bytes == fallback.effective_fit_gpu_memory_bytes
    assert row.fit_memory_imputation_reason == "measurement_unavailable"
    assert pd.notna(row.effective_prediction_gpu_memory_bytes)
    assert row.effective_workflow_gpu_memory_bytes == max(
        row.effective_fit_gpu_memory_bytes, row.effective_prediction_gpu_memory_bytes)


@pytest.mark.parametrize("source,digest", [("native", "pinned"), ("baseline", "other")])
def test_other_zero_peaks_are_valid_measurements(source, digest):
    frame = pd.DataFrame([{
        "method": "graphpfn", "origin_method": "graphpfn", "source": source,
        "status": "ok", "gpu_memory_applicable": True,
        "fit_gpu_memory_bytes": 0., "prediction_gpu_memory_bytes": 64.,
    }])
    digest = (analysis_policy()["historical_memory_omission"]["results_sha256"]
              if digest == "pinned" else digest)
    row = resources.prepare_memory(frame, baseline_results_sha256=digest).iloc[0]
    assert row.fit_memory_status == "reported_zero"
    assert row.effective_fit_gpu_memory_bytes == 0
    assert row.effective_workflow_gpu_memory_bytes == 64


@pytest.mark.parametrize("fallback_uses_cuda", [False, True], ids=["cpu-zero", "cuda-zero"])
def test_memory_replacement_requires_an_applicable_gcn_measurement(fallback_uses_cuda):
    frame = pd.DataFrame([
        {"method": method, "source": source, "status": status,
         "gpu_memory_applicable": applicable, "fit_gpu_memory_bytes": peak,
         "prediction_gpu_memory_bytes": peak, "dataset": "cora", "label_ratio": "50-25-25", "index": 0}
        for method, source, status, applicable, peak in [
            ("gcn", "baseline", "ok", fallback_uses_cuda, 0.),
            ("probe", "user", "oom", True, np.nan),
        ]
    ])
    fallback = frame[frame.method.eq("gcn")].set_index(["label_ratio", "dataset", "index"])
    if not fallback_uses_cuda:
        with pytest.raises(ValueError, match="CUDA-memory fallback is not applicable"):
            resources.prepare_memory(frame, fallback)
    else:
        row = resources.prepare_memory(frame, fallback).iloc[1]
        assert row.fit_memory_imputed and row.effective_fit_gpu_memory_bytes == 0


def test_resource_summary_never_averages_only_available_datasets(monkeypatch):
    monkeypatch.setattr(resources, "protocol", lambda: {"reference_configuration_ids": ["supervised/gcn/default"]})
    rows = []
    for dataset in ["a", "b"]:
        for method, cost in [("gcn", 1.), ("probe", 2. if dataset == "a" else np.nan)]:
            rows.append({"dataset": dataset, "index": 0, "label_ratio": "50-25-25",
                         "method": method, "family": "supervised", "variant": "default",
                         "config_id": f"supervised/{method}/default", "effective_workflow_seconds": cost})
    _, summary = resources.resource_tables(pd.DataFrame(rows), resources=("workflow_seconds",))
    row = summary[summary.method.eq("probe")].iloc[0]
    assert row.valid_datasets == 1 and not row.cost_complete
    assert pd.isna(row.median_dataset_cost) and pd.isna(row.mro_log2)


def test_report_does_not_invent_unresolved_reference_costs(baseline, tmp_path):
    from nodeground.integrity import verify_artifacts
    from nodeground.report import generate_report

    baseline.loc[baseline.method.eq("gvt"), "status"] = "oom"
    results = prepared(baseline)
    # No additional model-specific denominator is allowed when prepared input
    # still lacks an effective reference cost after the declared replacements.
    missing = results.method.eq("gcn") & results.variant.eq("default")
    results.loc[missing, "effective_workflow_seconds"] = np.nan
    board = leaderboard(results)
    generate_report(output=tmp_path, baseline=baseline, prepared=(results, board), mode="lite",
                    figures=("workflow-pareto",), formats=("png",))
    metadata = json.loads((tmp_path / "report.json").read_text())
    assert metadata["schema_version"] == "nodeground.report.v1"
    assert metadata["analysis_protocol"] == "nodeground.analysis.v1"
    assert metadata["resource_reference_pool_id"] == "nodeground.resources.reference32.v1"
    assert "50-25-25/workflow-pareto" in metadata["omitted_figures"]
    exclusions = pd.read_csv(tmp_path / "pareto-exclusions.csv")
    assert len(exclusions) == len(board)
    assert not (tmp_path / "50-25-25/workflow-pareto.png").exists()
    verify_artifacts(tmp_path / "report.json")


def test_elo_labels_expose_success_and_score_replacement():
    from nodeground.reporting.elo import _method_labels

    points = {"gvt": [SimpleNamespace(variant="canonical", success_pct=80., imputed_pct=20.)]}
    labels = _method_labels(points, ["gvt"], None, {"gvt": "GVT"})
    assert labels == ["GVT\nS80.0 / R20.0"]
