"""Known-answer examples for public comparison statistics."""

import math

import pandas as pd
import pytest

from nodeground import analysis, resources
from nodeground.reporting.pareto import pareto_front
from nodeground.reporting.pareto_data import ParetoPoint


@pytest.fixture(scope="module")
def comparison_rows():
    rows = []
    # A wins the first dataset; the second has one loss and one tie.
    for dataset, index, scores, durations in (
        ("small", 0, (0.8, 0.6), (2.0, 8.0)),
        ("large", 0, (0.6, 0.8), (1.0, 8.0)),
        ("large", 1, (0.7, 0.7), (3.0, 16.0)),
    ):
        for method, display, score, duration in zip(("gcn", "custom"), ("A", "B"), scores, durations):
            rows.append({
                "dataset": dataset, "index": index, "label_ratio": "50-25-25",
                "config_id": f"supervised/{method}/default", "family": "supervised",
                "method": method, "variant": "default", "display_name": display,
                "effective_primary_score": score, "effective_workflow_seconds": duration,
                "performance_imputed": False, "status": "ok", "source": "local",
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def board(comparison_rows):
    workflow = pd.DataFrame([
        {"label_ratio": "50-25-25", "config_id": f"supervised/{method}/default",
         "resource": "workflow_seconds", "mro_log2": overhead,
         "median_dataset_cost": duration, "cost_complete": True, "valid_datasets": 2,
         "overhead_complete": True, "incomplete_reference_datasets": 0, "resource_imputed_pct": 0.}
        for method, overhead, duration in (
            ("gcn", 0.0, 2.0),
            ("custom", (2.0 + math.log2(6)) / 2, 10.0),
        )
    ])
    return analysis.leaderboard(comparison_rows, resource_summary=workflow).set_index("display_name")


def test_leaderboard_balances_datasets_and_counts_ties_half(board):
    # Split counts do not give the larger dataset more weight.
    assert board.mean_rank.to_dict() == pytest.approx({"A": 1.375, "B": 1.625})
    assert board.mean_winrate.to_dict() == pytest.approx({"A": 0.625, "B": 0.375})
    assert board.improvability_pct.to_dict() == pytest.approx({"A": 12.5, "B": 25.0})
    assert (board.improvability_ci95_low_pct <= board.improvability_pct).all()
    assert (board.improvability_pct <= board.improvability_ci95_high_pct).all()


def test_elo_matches_weighted_pairwise_odds_and_calibration(board):
    # Dataset-balanced wins are 1.25 : 0.75, hence odds 5 : 3.
    assert board.loc["A", "elo_rating"] == pytest.approx(1000.0)
    difference = board.loc["A", "elo_rating"] - board.loc["B", "elo_rating"]
    assert difference == pytest.approx(400 * math.log10(5 / 3), abs=0.1)
    assert (board.elo_ci95_low <= board.elo_rating).all()
    assert (board.elo_rating <= board.elo_ci95_high).all()


def test_pairwise_matrix_compares_dataset_mean_scores(comparison_rows):
    # A wins the small dataset, B wins the large dataset's mean score.
    matrix = {row["method"]: row for row in analysis.dataset_winrates(comparison_rows)}
    assert matrix["A"]["B"] == 50.0
    assert matrix["B"]["A"] == 50.0
    assert matrix["A"]["A"] is None and matrix["B"]["B"] is None


def test_workflow_costs_use_split_medians_and_a_fixed_reference(comparison_rows, monkeypatch):
    monkeypatch.setattr(resources, "protocol", lambda: {
        "reference_configuration_ids": ["supervised/gcn/default"],
    })
    cells, summary = resources.resource_tables(comparison_rows, resources=("workflow_seconds",))
    candidate = cells[cells.method.eq("custom")].set_index("dataset")
    assert candidate.median_cost.to_dict() == {"large": 12.0, "small": 8.0}
    assert candidate.reference_cost.to_dict() == {"large": 2.0, "small": 2.0}
    row = summary[summary.method.eq("custom")].iloc[0]
    assert row.median_dataset_cost == 10.0
    assert row.mro_log2 == pytest.approx((math.log2(6) + 2.0) / 2)
    assert row.cost_complete and row.valid_datasets == 2


@pytest.mark.parametrize("gpu_memory_applicable", [False, True], ids=["cpu", "cuda"])
@pytest.mark.parametrize("observed", [None, 0, 64], ids=["missing", "zero", "positive"])
def test_memory_applicability_uses_the_stored_flag(
        gpu_memory_applicable, observed, monkeypatch):
    monkeypatch.setattr(resources, "protocol", lambda: {
        "reference_configuration_ids": ["supervised/gcn/default"],
        "resources": {"fit_peak_memory": {"ineligible_configurations": []}},
    })
    rows = pd.DataFrame([
        {"method": method, "source": source, "status": "ok", "family": "supervised",
         "variant": "default", "config_id": f"supervised/{method}/default",
         "dataset": "cora", "label_ratio": "50-25-25", "index": 0, "imputed": False,
         "gpu_memory_applicable": applicable, "fit_gpu_memory_bytes": fit,
         "prediction_gpu_memory_bytes": prediction}
        for method, source, applicable, fit, prediction in (
            ("gcn", "baseline", True, 512, 1024),
            ("custom", "user", gpu_memory_applicable,
             observed, observed),
        )
    ])
    if gpu_memory_applicable and observed is None:
        with pytest.raises(ValueError, match="Successful run lacks valid CUDA peak"):
            resources.prepare_memory(rows)
        return
    prepared = resources.prepare_memory(rows)
    candidate = prepared[prepared.method.eq("custom")].iloc[0]
    cpu = not gpu_memory_applicable
    expected_status = ("not_applicable" if cpu else
                       "reported_zero" if observed == 0 else "observed")
    for phase in ("fit", "prediction", "workflow"):
        value = candidate[f"effective_{phase}_gpu_memory_bytes"]
        if cpu:
            assert pd.isna(value)
        else:
            assert value == observed
        assert candidate[f"{phase}_memory_status"] == expected_status
        raw = candidate[f"observed_{phase}_gpu_memory_bytes"]
        assert pd.isna(raw) if observed is None else raw == observed
    cells, summary = resources.resource_tables(
        prepared, resources=("fit_peak_memory", "prediction_peak_memory", "workflow_peak_memory"))
    assert set(cells[cells.method.eq("custom")].status) == {"not_applicable" if cpu else "ok"}
    assert set(summary[summary.method.eq("custom")].applicable_datasets) == {0 if cpu else 1}


def test_pareto_front_minimizes_both_cost_and_improvability():
    points = [
        ParetoPoint(
            config_id=f"supervised/{method}/default", family="supervised", method=method,
            variant="default", label_ratio="50-25-25", resource="workflow_seconds",
            improvability_pct=error, improvability_ci95_low_pct=error,
            improvability_ci95_high_pct=error, mro_log2=cost, cost_multiplier=2**cost,
        )
        for method, cost, error in (
            ("fast", 0.0, 30.0), ("balanced", 1.0, 10.0), ("accurate", 2.0, 0.0),
            ("dominated", 2.0, 20.0), ("equal", 1.0, 10.0),
        )
    ]
    assert [point.method for point in pareto_front(points)] == ["fast", "balanced", "equal", "accurate"]
