"""Export Compare models aggregates from the unchanged pinned observations.

Run with the same NodeGround source tree and environment as export_data.py.
No training, confidence intervals, or source-package writes are performed. The
website receives pairwise rates and subgroup ranks, never per-run observations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from export_data import (
    METRIC_DEFINITIONS,
    clean, metric_frame, source_check,
)
from nodeground.integrity import analysis_environment, sha256, verify_reference
from nodeground.reporting.dataset_groups import figure_6_subgroup_dimensions
from nodeground.results import prepare_results


def pairwise_percent(frame, config_ids):
    """Native dataset-balanced, index-level wins with half credit for ties.

    Preserve the native float32 accumulation and error comparison, including
    for loss metrics already oriented by metric_frame. Both budgets remain
    distinct indices and receive equal weight within their original graph.
    """
    n = len(config_ids)
    wins = np.zeros((n, n), dtype=np.float32)
    matches = np.zeros_like(wins)
    for _dataset, group in frame.groupby("dataset", sort=True):
        values = group.pivot(index="index", columns="config_id", values="effective_primary_score")
        values = values.reindex(columns=config_ids).sort_index()
        if values.isna().any().any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError("Pairwise observations are incomplete")
        task_wins, task_matches = np.zeros_like(wins), np.zeros_like(matches)
        for row in values.to_numpy():
            errors = 1.0 - row
            block = (errors[:, None] < errors[None, :]).astype(np.float32)
            block += 0.5 * (errors[:, None] == errors[None, :]).astype(np.float32)
            np.fill_diagonal(block, 0.0)
            task_wins += block
            match = np.ones_like(matches)
            np.fill_diagonal(match, 0.0)
            task_matches += match
        wins += task_wins / len(values)
        matches += task_matches / len(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = wins / matches
    np.fill_diagonal(rate, np.nan)
    return rate.astype(float) * 100.0


def average_ranks(values, *, higher):
    """Paper's rank-of-index-mean convention; 1 is best, average near ties."""
    values = np.asarray(values, dtype=float)
    order = sorted(range(len(values)), key=lambda i: (-values[i] if higher else values[i], i))
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and abs(values[order[stop]] - values[order[start]]) <= 1e-12:
            stop += 1
        ranks[order[start:stop]] = ((start + 1) + stop) / 2.0
        start = stop
    return ranks


def subgroup_ranks(frame, config_ids, descriptors, *, higher):
    """Rank every graph-budget mean in the full pool, then average by graph."""
    means = frame.groupby(["dataset", "source_label_ratio", "config_id"]).metric_value.mean()
    graph_ranks = {}
    for dataset in sorted(frame.dataset.unique()):
        budget_ranks = []
        for ratio in sorted(frame.loc[frame.dataset.eq(dataset), "source_label_ratio"].unique()):
            values = means.loc[dataset, ratio].reindex(config_ids).to_numpy()
            if not np.isfinite(values).all():
                raise ValueError("Subgroup score means are incomplete")
            budget_ranks.append(average_ranks(values, higher=higher))
        graph_ranks[dataset] = np.mean(budget_ranks, axis=0)
    columns = []
    for _section, dimensions in figure_6_subgroup_dimensions():
        for dimension, label, groups in dimensions:
            if dimension == "feature_alignment":
                continue
            for subgroup in groups:
                members = [dataset for dataset in graph_ranks
                           if descriptors[dataset][f"subgroup_{dimension}"] == subgroup]
                if len(members) < 2:
                    continue
                columns.append({
                    "dimension_key": dimension,
                    "dimension_label": label.replace("\n", " "),
                    "label": subgroup,
                    "dataset_ids": members,
                    "n_datasets": len(members),
                    "n_conditions": len(frame[frame.dataset.isin(members)]
                                        [["dataset", "source_label_ratio"]].drop_duplicates()),
                    "mean_ranks": np.mean([graph_ranks[dataset] for dataset in members], axis=0).tolist(),
                })
    return columns


def export(source_package, data_directory, output):
    reference = verify_reference()
    environment = analysis_environment()
    verified_source = source_check(source_package, reference)
    data_directory = Path(data_directory)
    base_path, metric_path = data_directory / "leaderboard.json", data_directory / "metrics.json"
    base = json.loads(base_path.read_text())
    metrics = json.loads(metric_path.read_text())
    if metrics["metadata"]["base_snapshot_sha256"] != sha256(base_path):
        raise ValueError("Metric supplement is not bound to this leaderboard snapshot")
    for metadata in (base["metadata"], metrics["metadata"]):
        if (metadata["source_revision"] != reference["source"]["revision"]
                or metadata["code_fingerprint"] != environment["code_sha256"]
                or metadata["source_fingerprint"] != reference["source_sha256"]):
            raise ValueError("Website source provenance differs from pinned observations")
    descriptors = {row["dataset"]: row for row in base["datasets"]}
    config_ids = [row["config_id"] for row in base["configurations"]]
    if len(config_ids) != 36 or len(set(config_ids)) != 36:
        raise ValueError("Expected the complete 36-configuration comparison pool")
    input_files = {base_path.name: sha256(base_path), metric_path.name: sha256(metric_path)}
    persisted_views = []
    for metric, url in metrics["metric_views_files"].items():
        path = data_directory / Path(url).name
        recorded = metrics["metadata"]["data_files"][url]["sha256"]
        if sha256(path) != recorded:
            raise ValueError(f"Metric view checksum differs: {metric}")
        input_files[path.name] = recorded
        for view in json.loads(path.read_text())["views"]:
            if view["metric_id"] != metric:
                raise ValueError("Metric view identity differs from its manifest")
            persisted_views.append(view)
    views, row_checks, maximum_difference, complement_error = [], 0, 0.0, 0.0
    prepared_by_mode = {}
    metric_frames = {}
    for view in persisted_views:
        mode, metric, ratio, task = (view[k] for k in ("mode", "metric_id", "label_ratio", "task_type"))
        if mode not in prepared_by_mode:
            prepared_by_mode[mode] = prepare_results(mode=mode)
        key = mode, metric, ratio
        if key not in metric_frames:
            metric_frames[key] = metric_frame(prepared_by_mode[mode], metric, ratio)
        frame = metric_frames[key]
        if task != "all":
            frame = frame[frame.task_type.eq(task)]
        datasets = sorted(frame.dataset.unique())
        if datasets != sorted(view["dataset_ids"]):
            raise ValueError(f"Dataset scope differs: {view['id']}")
        expected_indices = sorted(view["comparison_indices"])
        if any(sorted(group["index"].unique()) != expected_indices
               for _dataset, group in frame.groupby("dataset")):
            raise ValueError(f"Comparison index scope differs: {view['id']}")
        if len(frame) != len(datasets) * len(expected_indices) * len(config_ids):
            raise ValueError(f"Observation scope differs: {view['id']}")
        matrix = pairwise_percent(frame, config_ids)
        by_config = {row["config_id"]: row for row in view["leaderboard"]}
        for position, config_id in enumerate(config_ids):
            difference = abs(float(np.nanmean(matrix[position])) / 100.0
                             - by_config[config_id]["mean_winrate"])
            if difference > 3e-7:
                raise ValueError(f"Win-rate row mean differs: {view['id']}/{config_id}: {difference}")
            maximum_difference = max(maximum_difference, difference)
            row_checks += 1
        off_diagonal = ~np.eye(len(config_ids), dtype=bool)
        complement_error = max(complement_error,
                               float(np.max(np.abs((matrix + matrix.T)[off_diagonal] - 100.0))))
        if not np.isfinite(matrix[off_diagonal]).all() or not ((matrix[off_diagonal] >= 0) & (matrix[off_diagonal] <= 100)).all():
            raise ValueError("Pairwise matrix values are invalid")
        columns = subgroup_ranks(frame, config_ids, descriptors,
                                 higher=METRIC_DEFINITIONS[metric]["higher_is_better"])
        views.append({
            "id": view["id"], "mode": mode, "label_ratio": ratio,
            "task_type": task, "metric_id": metric, "dataset_ids": datasets,
            "indices": view["indices"], "comparison_indices": expected_indices,
            "config_ids": config_ids, "pairwise_winrate": matrix.tolist(),
            "subgroups": columns,
        })
    result = {
        "schema_version": "nodeground.comparisons.v1",
        "metadata": {
            "source_repo": base["metadata"]["source_repo"],
            "source_revision": reference["source"]["revision"],
            "source_prefix": base["metadata"]["source_prefix"],
            "source_fingerprint": reference["source_sha256"],
            "code_fingerprint": environment["code_sha256"],
            "base_snapshot_sha256": sha256(base_path),
            "metric_supplement_sha256": sha256(metric_path),
            "input_files": input_files,
            "source_verification": verified_source,
            "analysis": {
                "pairwise_winrate": "Row configuration beats column configuration (%); native effective per-index metric comparisons; exact ties get half credit; equal index weight within each graph and equal graph weight. Losses are oriented so lower loss wins. The diagonal is null.",
                "subgroup_rank": "Paper rank-of-index-mean calculation: rank all 36 configurations within each graph and training budget using effective metric means, average ties within absolute tolerance 1e-12. For Both, average the two budget ranks within each graph, then equally average graphs within the subgroup. Rank 1 is best.",
                "subgroups": "Seven paper radar descriptor dimensions, excluding feature-label alignment; groups with at least two distinct eligible graphs. The population remains all 36 configurations when 2–4 models are selected or model visibility changes.",
                "scope": "Derived display aggregates only; unchanged pinned v1 results. No model reruns, observed-value edits, or new confidence intervals.",
            },
            "validation": {
                "views": len(views), "pairwise_row_mean_checks": row_checks,
                "maximum_row_mean_difference_fraction": maximum_difference,
                "maximum_complement_error_percent": complement_error,
            },
        },
        "views": views,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(clean(result), separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "sha256": sha256(output),
                      "size_bytes": output.stat().st_size,
                      **result["metadata"]["validation"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-package", type=Path, required=True)
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source_package, args.data_directory, args.output)
