"""Export a static presentation of NodeGround's pinned, shared analysis.

Install NodeGround from this source tree, fetch the v1 results with
``nodeground cache fetch``, then pass its verified package directory. The site
receives aggregate values only; it has no Hub credentials or raw trial data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cache_schema import LEADERBOARD_FIELDS, dataset_payload, metric_payload, view_payload

from nodeground.analysis import leaderboard
from nodeground.dataset_metadata import dataset_metadata
from nodeground.models.registry import family_label, get_method_spec
from nodeground.protocol import RATIOS, protocol
from nodeground.integrity import (
    analysis_environment, dataframe_sha256, sha256, verify_reference,
)
from nodeground.resources import RESOURCE_COLUMNS, resource_tables
from nodeground.results import load_baseline, prepare_results

SOURCE_MANIFEST_SHA256 = "d41a837c9aaa172b72121296212bfa5190b2f03088602059f364804a173e92ee"

METRIC_DEFINITIONS = {
    "primary": {"label": "Primary score", "eligible_task_types": ["binary", "multiclass"],
                "higher_is_better": True, "bounded": True, "min": 0, "max": 1},
    "accuracy": {"label": "Accuracy", "eligible_task_types": ["binary", "multiclass"],
                 "higher_is_better": True, "bounded": True, "min": 0, "max": 1},
    "auroc": {"label": "AUROC", "eligible_task_types": ["binary"],
              "higher_is_better": True, "bounded": True, "min": 0, "max": 1},
    "macro_f1": {"label": "Macro F1", "eligible_task_types": ["multiclass"],
                 "higher_is_better": True, "bounded": True, "min": 0, "max": 1},
    "class1_precision": {"label": "Class-1 precision", "eligible_task_types": ["binary"],
                         "higher_is_better": True, "bounded": True, "min": 0, "max": 1},
    "cross_entropy": {"label": "Cross-entropy", "eligible_task_types": ["multiclass"],
                      "higher_is_better": False, "bounded": False, "min": 0, "max": None},
    "binary_cross_entropy": {"label": "Binary cross-entropy", "eligible_task_types": ["binary"],
                             "higher_is_better": False, "bounded": False, "min": 0, "max": None},
}


def clean(value):
    """JSON null represents unknown observations; a reported zero stays zero."""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def source_check(root, reference):
    root = Path(root)
    manifest_path = root / "manifest.json"
    if sha256(manifest_path) != SOURCE_MANIFEST_SHA256:
        raise ValueError("Package manifest does not match the pinned v1 result package")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != "nodeground.package.v1" or manifest.get("status") != "complete":
        raise ValueError("A complete nodeground.package.v1 baseline is required")
    result_path = root / "results.parquet"
    digest = sha256(result_path)
    if (digest != reference["source_sha256"]
            or digest != reference["sha256"]
            or digest != manifest["files"]["results.parquet"]["sha256"]):
        raise ValueError("Final observations do not match the pinned v1 results")
    return {
        "results_sha256": digest,
        "manifest_sha256": sha256(manifest_path),
    }


def configurations(baseline):
    rows = baseline[["family", "method", "variant", "display_name"]].drop_duplicates()
    output = []
    for row in rows.sort_values(["family", "method", "variant"]).to_dict("records"):
        spec = get_method_spec(row["method"])
        output.append({**row,
            "config_id": "/".join(row[key] for key in ("family", "method", "variant")),
            "display_name": getattr(spec, "display_name", row["display_name"]),
            "description": spec.description,
            "family_label": family_label(row["family"]),
            "uses_graph_structure": row["method"] != "mlp",
        })
    return output


def dataset_rows(frame, cells, mode):
    resource_map = {}
    cell_fields = ["unit", "median_cost", "valid_indices", "required_indices",
                   "imputed_indices", "status", "reference_cost", "overhead_log2", "overhead_status"]
    for row in cells.to_dict("records"):
        key = (row["label_ratio"], row["dataset"], row["config_id"])
        resource_map.setdefault(key, {})[row["resource"]] = {field: row[field] for field in cell_fields}
    output = []
    for key, group in frame.groupby(["label_ratio", "dataset", "config_id"], sort=True):
        observed = group["observed_auroc_test"] if group.iloc[0].primary_metric == "auroc" else group["observed_accuracy_test"]
        complete = observed.notna().all()
        output.append({
            "mode": mode, "label_ratio": key[0], "dataset": key[1], "config_id": key[2],
            "primary_metric": group.iloc[0].primary_metric,
            "effective_score": float(group.effective_primary_score.mean()),
            "observed_score": float(observed.mean()) if complete else None,
            "valid_observed_indices": int(observed.notna().sum()),
            "required_indices": len(group),
            "performance_imputed_pct": float(100 * group.performance_imputed.mean()),
            "failed_runs": int(group.status.ne("ok").sum()),
            "resources": resource_map[key],
        })
    return output


def export(output, source_package):
    reference = verify_reference()
    environment = analysis_environment()
    verified_source = source_check(source_package, reference)
    datasets = dataset_metadata()
    datasets["task_type"] = np.where(datasets.num_classes.eq(2), "binary", "multiclass")
    datasets["primary_metric"] = np.where(datasets.task_type.eq("binary"), "auroc", "accuracy")
    views, detail, tables = [], [], {}
    for mode in ("full", "lite"):
        print(f"Preparing {mode} observations", flush=True)
        frame = prepare_results(mode=mode)
        cells, summaries = resource_tables(frame, mode=mode)
        detail.extend(dataset_rows(frame, cells, mode))
        for task in ("all", "binary", "multiclass"):
            selected = frame if task == "all" else frame[frame.task_type.eq(task)]
            print(f"Aggregating {mode}:{task}", flush=True)
            board = leaderboard(selected)[list(LEADERBOARD_FIELDS)]
            if task == "all":
                selected_summaries = summaries
            else:
                _, selected_summaries = resource_tables(selected, mode=mode)
            tables[f"{mode}:{task}"] = {
                "leaderboard_sha256": dataframe_sha256(board),
                "resource_summary_sha256": dataframe_sha256(selected_summaries),
                "prepared_results_sha256": dataframe_sha256(selected),
            }
            resource_map = {}
            for row in selected_summaries.to_dict("records"):
                key = (row["label_ratio"], row["config_id"])
                resource_map.setdefault(key, {})[row["resource"]] = {
                    field: value for field, value in row.items()
                    if field not in {"label_ratio", "config_id", "family", "method", "variant", "resource"}
                }
            for ratio in RATIOS:
                rows = board[board.label_ratio.eq(ratio)].to_dict("records")
                for row in rows:
                    row["resources"] = resource_map[(ratio, row["config_id"])]
                views.append({
                    "id": f"{mode}:{ratio}:{task}", "mode": mode, "label_ratio": ratio,
                    "task_type": task, "dataset_ids": sorted(selected.dataset.unique()),
                    "indices": protocol()["aggregation"]["indices_by_mode"][mode],
                    "leaderboard": rows,
                })
    result = {
        "schema_version": "nodeground.leaderboard.v1",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_repo": reference["source"]["repo_id"],
            "source_revision": reference["source"]["revision"], "source_prefix": "experiment_results/v1",
            "source_fingerprint": reference["source_sha256"],
            "bundled_results_fingerprint": reference["sha256"],
            "code_fingerprint": environment["code_sha256"],
            "analysis_environment": {key: environment[key] for key in
                                     ("package_version", "python_version", "dependencies")},
            "descriptor_source": reference["fixed_descriptor_source"],
            "input_files": reference["files"], "source_verification": verified_source,
            "counts": {"datasets": len(datasets), "methods": 21, "configurations": 36,
                       "label_ratios": 2, "full_rows": 18360, "lite_rows": 3672},
            "analysis": {
                "primary_metric": "AUROC for binary tasks; accuracy for multiclass tasks, on a 0–1 scale.",
                "elo": "Shared NodeGround Bradley–Terry Elo, dataset-balanced, GCN Default calibrated to 1000, 200 dataset bootstrap rounds, seed 0.",
                "mean_rank": "Ranks averaged over indices, then equally over datasets; ties share rank.",
                "mean_winrate": "Dataset-balanced fraction from 0 to 1.",
                "dataset_score": "Index-mean primary score. Observed score is null unless all requested indices are observed; effective score applies the declared GCN Default policy.",
                "performance_imputed_pct": "Percentage of replaced runs, including recorded failures, missing primary scores and declared pretraining overlap.",
                "resource_imputed_pct": "Percentage of datasets containing at least one replaced index for that resource.",
                "workflow_seconds": "fit_seconds + prediction_seconds for each run, then median over indices within each dataset.",
                "workflow_peak_memory": "Maximum of applicable allocated CUDA phase peaks per run, then median over indices within each dataset; not total device memory.",
                "cost_comparison": "Mean relative overhead (MRO), equal-dataset mean log2 overhead relative to the best eligible cost in the fixed 32-configuration pool. Use 2**mro_log2 for a multiplier. Raw seconds are scoped observations, not hardware-normalized timings.",
                "missing_values": "JSON null is missing or not applicable, not zero. Reported zero peaks remain zero; undefined overhead remains null.",
                "view_population": "Each view compares all 36 configurations on its recorded dataset scope. Hiding a model changes visibility, not Elo's comparison population.",
                "hardware_cohort": protocol()["hardware_cohort"],
                "memory_units": "bytes", "time_units": "seconds",
            },
            "analysis_tables": tables,
        },
        "datasets": datasets.sort_values("dataset").to_dict("records"),
        "configurations": configurations(load_baseline()),
        "views": views,
        "dataset_results": detail,
    }
    result = clean(result)
    validate(result)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    primary = result["views"]
    write_snapshot(result, output)
    export_metrics(output.parent / "metrics.json", output, primary, reference,
                   environment, verified_source)


def write_snapshot(result, output):
    """Keep first-page data small with lazy, separately hashed detail files."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result["dataset_results_files"] = {}
    inventory = {}
    detail = result.pop("dataset_results")
    for mode in ("full", "lite"):
        for ratio in RATIOS:
            rows = [row for row in detail if row["mode"] == mode and row["label_ratio"] == ratio]
            if len(rows) != 1836:
                raise ValueError("Dataset-detail scope is incomplete")
            name = f"cells-{mode}-{ratio}.json"
            path = output.parent / name
            path.write_text(json.dumps({"dataset_results": dataset_payload(rows)}, separators=(",", ":"), allow_nan=False) + "\n")
            url = f"data/{name}"
            result["dataset_results_files"][f"{mode}:{ratio}"] = url
            inventory[url] = {"sha256": sha256(path), "size_bytes": path.stat().st_size,
                              "rows": len(rows), "mode": mode, "label_ratio": ratio}
    views = result.pop("views")
    result["metadata"]["data_files"] = inventory
    output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"output": output.name, "size_bytes": output.stat().st_size,
                      "sha256": sha256(output), "views": len(views),
                      "dataset_results": len(detail), "detail_files": inventory}), flush=True)


def validate(data):
    if len(data["datasets"]) != 51 or len(data["configurations"]) != 36 or len(data["views"]) != 12:
        raise ValueError("Static cohort counts do not match the benchmark")
    if len(data["dataset_results"]) != 7344:
        raise ValueError("Per-dataset comparison coverage is incomplete")
    for view in data["views"]:
        if len(view["leaderboard"]) != 36:
            raise ValueError("A leaderboard view lacks configurations")
        for row in view["leaderboard"]:
            if row["datasets"] != len(view["dataset_ids"]) or row["runs"] != len(view["dataset_ids"]) * len(view["indices"]):
                raise ValueError("Leaderboard scope differs from recorded selection")
            if set(row["resources"]) != set(RESOURCE_COLUMNS):
                raise ValueError("Canonical resource summary coverage is incomplete")
    for row in data["dataset_results"]:
        if set(row["resources"]) != set(RESOURCE_COLUMNS):
            raise ValueError("Canonical dataset resource coverage is incomplete")


def metric_frame(frame, metric, ratio):
    """Make comparison-only identities; persisted observations remain unchanged."""
    selected = frame[frame.task_type.isin(METRIC_DEFINITIONS[metric]["eligible_task_types"])].copy()
    if ratio != "both":
        selected = selected[selected.label_ratio.eq(ratio)].copy()
    selected["source_label_ratio"] = selected.label_ratio
    selected["partition_index"] = selected["index"]
    if metric == "primary":
        selected["metric_value"] = selected.effective_primary_score
        selected["observed_metric_value"] = np.where(
            selected.task_type.eq("binary"), selected.observed_auroc_test,
            selected.observed_accuracy_test)
    else:
        selected["metric_value"] = selected[f"effective_{metric}_test"]
        selected["observed_metric_value"] = selected[f"observed_{metric}_test"]
    values = selected.metric_value.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Applicable effective metric is incomplete: {metric}")
    if METRIC_DEFINITIONS[metric]["bounded"] and ((values < 0) | (values > 1)).any():
        raise ValueError(f"Bounded metric is outside 0–1: {metric}")
    selected["effective_primary_score"] = (selected.metric_value if METRIC_DEFINITIONS[metric]["higher_is_better"]
                                           else -selected.metric_value)
    if ratio == "both":
        # Keep graph clusters together. Unique derived indices prevent the two
        # budgets from overwriting one another in native (dataset, index) keys.
        selected["index"] = selected.label_ratio.map({key: slot * 5 for slot, key in enumerate(RATIOS)}) + selected["index"]
        selected["label_ratio"] = "both"
    return selected


def point_statistics(frame):
    """Use NodeGround's native point fit and rank/win-rate reductions, without CIs."""
    from nodeground.statistics import _ELO_CALIBRATION_KEY, _fit_mle_elo, _tabarena_metrics

    groups = dict(tuple(frame.groupby(["family", "method", "variant"], sort=True)))
    keys = sorted(groups)
    observations = {key: [SimpleNamespace(dataset=row.dataset, index=row.index,
                                         test_metric=row.effective_primary_score)
                         for row in group.itertuples()] for key, group in groups.items()}
    values = {key: {(row.dataset, row.index): row.test_metric for row in observations[key]}
              for key in keys}
    run_keys = sorted(set(zip(frame.dataset, frame["index"])))
    datasets = sorted(frame.dataset.unique())
    dataset_positions = {dataset: position for position, dataset in enumerate(datasets)}
    indices_per_dataset = frame[["dataset", "index"]].drop_duplicates().groupby("dataset").size()
    battles = []
    for dataset, index in run_keys:
        weight = 1.0 / indices_per_dataset[dataset]
        for left_position, left in enumerate(keys):
            left_value = values[left][(dataset, index)]
            for right_position in range(left_position + 1, len(keys)):
                right_value = values[keys[right_position]][(dataset, index)]
                score = 1.0 if left_value > right_value else 0.0 if left_value < right_value else 0.5
                battles.append((left_position, right_position, score, weight,
                                dataset_positions[dataset]))
    ratings = _fit_mle_elo(battles, num_points=len(keys))
    offset = 1000.0 - ratings[keys.index(_ELO_CALIBRATION_KEY)]
    ranks, improvability, _, _, winrates, _ = _tabarena_metrics(observations, keys, run_keys)
    return {group.iloc[0].config_id: {
        "elo_rating": float(ratings[position] + offset),
        "mean_rank": ranks[key], "mean_winrate": winrates[key],
        "improvability_pct": improvability[key],
    } for position, key in enumerate(keys) for group in [groups[key]]}


def raw_score_summary(frame):
    output = {}
    for config_id, group in frame.groupby("config_id", sort=True):
        output[config_id] = {
            "mean_score": float(group.groupby("dataset").metric_value.mean().mean()),
            "observed_mean_score": (float(group.groupby("dataset").observed_metric_value.mean().mean())
                                    if group.observed_metric_value.notna().all() else None),
            "valid_observed_runs": int(group.observed_metric_value.notna().sum()),
        }
    return output


def metric_detail_rows(frame, mode):
    output = []
    for key, group in frame.groupby(["label_ratio", "dataset", "config_id"], sort=True):
        task = group.iloc[0].task_type
        record = {"mode": mode, "label_ratio": key[0], "dataset": key[1],
                  "config_id": key[2], "primary_metric": group.iloc[0].primary_metric,
                  "metrics": {}}
        for metric, definition in METRIC_DEFINITIONS.items():
            applicable = task in definition["eligible_task_types"]
            if applicable:
                if metric == "primary":
                    effective = group.effective_primary_score
                    observed = group.observed_auroc_test if task == "binary" else group.observed_accuracy_test
                else:
                    effective, observed = group[f"effective_{metric}_test"], group[f"observed_{metric}_test"]
            record["metrics"][metric] = {
                "applicable": applicable,
                "effective_score": float(effective.mean()) if applicable else None,
                "observed_score": (float(observed.mean()) if applicable and observed.notna().all() else None),
                "valid_observed_indices": int(observed.notna().sum()) if applicable else 0,
                "required_indices": len(group),
                "performance_imputed_pct": float(100 * group.performance_imputed.mean()) if applicable else None,
            }
        output.append(record)
    return output


def export_metrics(output, base_snapshot, primary, reference, environment, verified_source):
    """Write metric views, reusing the original primary statistics in memory."""
    base_snapshot = Path(base_snapshot)
    base = json.loads(base_snapshot.read_text())
    metadata = base["metadata"]
    if (metadata["source_revision"] != reference["source"]["revision"]
            or metadata["source_fingerprint"] != reference["source_sha256"]
            or metadata["bundled_results_fingerprint"] != reference["sha256"]
            or metadata["input_files"] != reference["files"]
            or metadata["code_fingerprint"] != environment["code_sha256"]):
        raise ValueError("Base snapshot differs from the pinned analysis")
    output = Path(output)
    if output.resolve() == base_snapshot.resolve():
        raise ValueError("Metric export must not overwrite the catalog snapshot")
    output.parent.mkdir(parents=True, exist_ok=True)
    base_views = {view["id"]: view for view in primary}
    resources_cache, points_cache = {}, {}
    views_by_metric = {metric: [] for metric in METRIC_DEFINITIONS}
    files, detail_files, analysis_tables = {}, {}, {}
    point_check_count, maximum_point_difference = 0, 0.0
    both_checks = []

    def save(name, payload):
        path = output.parent / name
        path.write_text(json.dumps(clean(payload), separators=(",", ":"), allow_nan=False) + "\n")
        url = f"data/{name}"
        files[url] = {"sha256": sha256(path), "size_bytes": path.stat().st_size}
        return url

    for mode in ("full", "lite"):
        print(f"Preparing metric views for {mode}", flush=True)
        frame = prepare_results(mode=mode)
        for ratio in RATIOS:
            detail = metric_detail_rows(frame[frame.label_ratio.eq(ratio)], mode)
            if len(detail) != 1836:
                raise ValueError("Metric-detail scope is incomplete")
            detail_files[f"{mode}:{ratio}"] = save(f"metrics-{mode}-{ratio}.json", {"dataset_results": metric_payload(detail)})

        for metric, definition in METRIC_DEFINITIONS.items():
            print(f"Aggregating {mode}:{metric}", flush=True)
            for ratio in (*RATIOS, "both"):
                metric_selected = metric_frame(frame, metric, ratio)
                for task in ("all", "binary", "multiclass"):
                    selected = metric_selected if task == "all" else metric_selected[metric_selected.task_type.eq(task)]
                    if selected.empty:
                        continue
                    dataset_ids = sorted(selected.dataset.unique())
                    actual_cohort = ("all" if len(set(selected.task_type)) == 2 else str(selected.iloc[0].task_type))
                    condition_count = len(dataset_ids) * (2 if ratio == "both" else 1)
                    cache_key = (mode, ratio, actual_cohort)
                    if cache_key not in resources_cache:
                        if ratio != "both":
                            original = base_views[f"{mode}:{ratio}:{actual_cohort}"]
                            resources_cache[cache_key] = {row["config_id"]: row["resources"] for row in original["leaderboard"]}
                        else:
                            condition_frame = selected.copy()
                            condition_frame["dataset"] = condition_frame.dataset + "::" + condition_frame.source_label_ratio
                            condition_frame["index"] = condition_frame.partition_index
                            _, summary = resource_tables(condition_frame, mode=mode)
                            if not summary.datasets.eq(condition_count).all():
                                raise ValueError("Both resource conditions are incomplete")
                            resource_map = {}
                            for row in summary.to_dict("records"):
                                resource_map.setdefault(row["config_id"], {})[row["resource"]] = {
                                    key: value for key, value in row.items()
                                    if key not in {"label_ratio", "config_id", "family", "method", "variant", "resource"}}
                                resource_map[row["config_id"]][row["resource"]].update(
                                    actual_datasets=len(dataset_ids), evaluation_conditions=condition_count)
                            resources_cache[cache_key] = resource_map
                            analysis_tables[f"{mode}:{ratio}:{actual_cohort}:resources"] = dataframe_sha256(summary)
                    resource_map = resources_cache[cache_key]
                    canonical_metric = ("auroc" if actual_cohort == "binary" else "accuracy") if metric == "primary" and actual_cohort != "all" else metric
                    point_key = (*cache_key, canonical_metric)
                    if point_key not in points_cache:
                        points_cache[point_key] = point_statistics(selected)
                    points = points_cache[point_key]
                    raw_means = raw_score_summary(selected)
                    rows = []
                    if metric == "primary" and ratio != "both":
                        original = base_views[f"{mode}:{ratio}:{task}"]
                        for original_row in original["leaderboard"]:
                            point = points[original_row["config_id"]]
                            for field in ("elo_rating", "mean_rank", "mean_winrate", "improvability_pct"):
                                difference = abs(point[field] - original_row[field])
                                maximum_point_difference = max(maximum_point_difference, difference)
                                if difference > 1e-10:
                                    raise ValueError(f"Native point reconstruction differs: {original['id']}:{field}")
                                point_check_count += 1
                            rows.append({**original_row, **raw_means[original_row["config_id"]]})
                    else:
                        for config_id, group in selected.groupby("config_id", sort=True):
                            identity = group.iloc[0]
                            workflow = resource_map[config_id]["workflow_seconds"]
                            overhead = workflow["mro_log2"]
                            row = {
                                "label_ratio": ratio, "mode": mode, "config_id": config_id,
                                "family": identity.family, "method": identity.method,
                                "variant": identity.variant, "display_name": identity.display_name,
                                "datasets": len(dataset_ids), "runs": len(group),
                                **points[config_id], "elo_ci95_low": None, "elo_ci95_high": None,
                                "improvability_ci95_low_pct": None, "improvability_ci95_high_pct": None,
                                "mro_log2": overhead, "cost_multiplier": 2 ** overhead if overhead is not None and np.isfinite(overhead) else None,
                                "median_workflow_seconds": workflow["median_dataset_cost"],
                                "performance_imputed_pct": float(100 * group.performance_imputed.mean()),
                                "resource_imputed_pct": workflow["resource_imputed_pct"],
                                "failed_runs": int(group.status.ne("ok").sum()), "source": identity.source,
                                "resources": resource_map[config_id], **raw_means[config_id],
                            }
                            if not definition["bounded"]:
                                row["improvability_pct"] = None
                            rows.append(row)
                        rows.sort(key=lambda row: row["elo_rating"], reverse=True)
                    indices = sorted(selected["index"].unique())
                    if ratio == "both":
                        actual = selected.groupby(["config_id", "dataset", "source_label_ratio"]).size()
                        required = len(protocol()["aggregation"]["indices_by_mode"][mode])
                        if not actual.eq(required).all() or len(indices) != 2 * required:
                            raise ValueError("Both must give equal weight to each budget within each graph")
                        both_checks.append({"mode": mode, "metric": metric, "task_type": task,
                                            "actual_datasets": len(dataset_ids), "evaluation_conditions": condition_count,
                                            "comparison_indices": indices})
                    scope_note = ("All graphs compatible with this metric." if task == "all" and len(definition["eligible_task_types"]) == 1
                                  else "Selected task cohort.")
                    view_id = f"{mode}:{ratio}:{task}:{metric}"
                    analysis_tables[view_id] = {"prepared_results_sha256": dataframe_sha256(selected),
                                               "leaderboard_sha256": dataframe_sha256(pd.DataFrame([
                                                   {key: value for key, value in row.items() if key != "resources"} for row in rows]))}
                    views_by_metric[metric].append({
                        "id": view_id, "mode": mode, "label_ratio": ratio, "task_type": task,
                        "metric_id": metric, "dataset_ids": dataset_ids,
                        "actual_datasets": len(dataset_ids), "evaluation_conditions": condition_count,
                        "indices": protocol()["aggregation"]["indices_by_mode"][mode],
                        "comparison_indices": indices,
                        "resource_condition_ids": ([f"{dataset}::{budget}" for dataset in dataset_ids for budget in RATIOS]
                                                   if ratio == "both" else dataset_ids),
                        "point_estimates_only": not (metric == "primary" and ratio != "both"),
                        "scope_note": scope_note, "leaderboard": rows,
                    })
    metric_files = {metric: save(f"views-{metric}.json", {"views": view_payload(views)}) for metric, views in views_by_metric.items()}
    result = {
        "schema_version": "nodeground.metric-supplement.v1",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_repo": reference["source"]["repo_id"], "source_revision": reference["source"]["revision"],
            "source_prefix": "experiment_results/v1", "source_fingerprint": reference["source_sha256"],
            "code_fingerprint": environment["code_sha256"],
            "base_snapshot_sha256": sha256(base_snapshot), "source_verification": verified_source,
            "metric_definitions": METRIC_DEFINITIONS, "point_estimates_only": True,
            "analysis_environment": {key: environment[key] for key in ("package_version", "python_version", "dependencies")},
            "definitions": {
                "both_performance": "Keep actual graph IDs; comparison-only indices encode budget_slot*5+original_index. Both budgets have equal weight within each graph, and graphs have equal weight. Elo is refitted from pooled comparisons, not averaged from budget-specific Elo ratings.",
                "both_resources": "Reduce indices within each graph and budget separately with native resource_tables; normalize to the fixed reference pool for that graph-budget condition and equally average condition overheads. There are 51 actual graphs and 102 graph-budget conditions in the full all-task cohort. Resource replacement percentages count conditions in Both views.",
                "point_estimates": "Supplemental comparisons use the native Bradley–Terry point fit and GCN Default calibration to 1000, plus native rank, win-rate and bounded-score improvability reductions. No bootstrap confidence intervals are computed; corresponding fields are null. Original primary single-budget confidence intervals are retained.",
                "losses": "Cross-entropy losses stay in original units. Comparative Elo, ranks and win rates use negative loss so lower loss is better. Improvability and its confidence intervals are not defined for losses and remain null.",
                "mean_score": "Equal-graph mean of index-mean effective test metrics; Both first combines equal numbers of indices from each budget within each graph. Primary score combines binary AUROC and multiclass accuracy and is not one uniform raw metric.",
                "observed_mean_score": "Available only when every requested applicable observation is present; incomplete coverage remains null.",
                "metric_replacement": "Use existing prepare_results effective metric fields and its original primary-score replacement policy. No selected-metric-specific imputation is introduced; inapplicable task metrics stay null.",
                "dataset_details": "Metric-detail files retain the two budgets separately; they are not pooled into an invented per-dataset Both observation.",
            },
            "analysis_tables": analysis_tables, "data_files": files,
            "validation": {"primary_point_field_comparisons": point_check_count,
                           "maximum_primary_point_difference": maximum_point_difference,
                           "both_scope_checks": both_checks,
                           "views": sum(len(views) for views in views_by_metric.values()),
                           "metric_detail_rows": 7344},
        },
        "metric_views_files": metric_files, "metric_results_files": detail_files,
    }
    output.write_text(json.dumps(clean(result), separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"output": output.name, "sha256": sha256(output), "size_bytes": output.stat().st_size,
                      "views": result["metadata"]["validation"]["views"], "files": files}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-package", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/leaderboard.json"))
    args = parser.parse_args()
    export(args.output, args.source_package)
