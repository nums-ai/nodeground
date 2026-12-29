"""Shared, dataset-balanced aggregation from the effective run table."""
from types import SimpleNamespace

import pandas as pd
import numpy as np

from .protocol import analysis_policy
from .resources import resource_tables
from .statistics import _elo_ratings, _tabarena_metrics


def leaderboard(results, *, resource_summary=None):
    if resource_summary is None:
        _, resource_summary = resource_tables(results, resources=("workflow_seconds",))
    workflow = resource_summary.loc[resource_summary.resource.eq("workflow_seconds")].set_index(
        ["label_ratio", "config_id"], verify_integrity=True,
    )
    output = []
    policy = analysis_policy()
    for ratio, frame in results.groupby("label_ratio", sort=True):
        groups = dict(tuple(frame.groupby(["family", "method", "variant"], sort=True)))
        keys = sorted(groups)
        observations = {key: [SimpleNamespace(dataset=r.dataset, index=r.index, test_metric=r.effective_primary_score)
                             for r in group.itertuples()] for key, group in groups.items()}
        runs = sorted(set(zip(frame.dataset, frame["index"])))
        elo, low, high, _ = _elo_ratings(observations, keys, runs)
        rank, imp, imp_low, imp_high, wins, _ = _tabarena_metrics(observations, keys, runs)
        for key, group in groups.items():
            row = group.iloc[0]
            cost = workflow.loc[(ratio, row.config_id)]
            overhead = cost.mro_log2
            failed = int(group.status.ne("ok").sum())
            reasons = []
            if not np.isfinite(group.effective_primary_score).all():
                reasons.append("incomplete_performance")
            if not cost.cost_complete:
                reasons.append("incomplete_workflow_cost")
            if not cost.overhead_complete:
                reasons.append("incomplete_reference" if cost.incomplete_reference_datasets
                               else "undefined_workflow_overhead")
            output.append({"label_ratio": ratio, "mode": "lite" if len(group["index"].unique()) == 1 else "full",
                "analysis_protocol": policy["id"],
                "config_id": row.config_id, "family": key[0], "method": key[1], "variant": key[2],
                "model_selector": row.get("model_selector", row.method),
                "display_name": row.display_name, "datasets": group.dataset.nunique(), "runs": len(group),
                "elo_rating": elo[key], "elo_ci95_low": low[key], "elo_ci95_high": high[key],
                "mean_rank": rank[key], "mean_winrate": wins[key], "improvability_pct": imp[key],
                "improvability_ci95_low_pct": imp_low[key], "improvability_ci95_high_pct": imp_high[key],
                "mro_log2": overhead, "cost_multiplier": 2**overhead,
                "median_workflow_seconds": cost.median_dataset_cost,
                "performance_imputed_pct": 100*group.performance_imputed.mean(),
                "cost_imputed_pct": 100*group.get("cost_imputed", pd.Series(False, index=group.index)).mean(),
                "resource_imputed_pct": cost.resource_imputed_pct,
                "successful_runs": len(group) - failed, "success_pct": 100*(len(group)-failed)/len(group),
                "workflow_cost_complete": bool(cost.cost_complete),
                "workflow_cost_valid_datasets": int(cost.valid_datasets),
                "pareto_eligible": not reasons, "pareto_exclusion_reason": ";".join(reasons),
                "failed_runs": failed, "source": row.source})
    return pd.DataFrame(output).sort_values(["label_ratio", "elo_rating"], ascending=[True, False])


def predictive_rows(results):
    """One configuration per method: tuned Supervised or the Foundation setting."""
    tuned = set(results.loc[results.variant.eq("hp_tuned"), "method"])
    return results[~(results.method.isin(tuned) & results.variant.eq("default"))].copy()


def dataset_winrates(frame):
    values = frame.groupby(["dataset", "display_name"]).effective_primary_score.mean().unstack()
    ordered = values.rank(axis=1, ascending=False).mean().sort_values().index
    rows = []
    for left in ordered:
        row = {"method": left}
        for right in ordered:
            delta = values[left] - values[right]
            row[right] = None if left == right else float(100*((delta > 0)+0.5*(delta == 0)).mean())
        rows.append(row)
    return rows
