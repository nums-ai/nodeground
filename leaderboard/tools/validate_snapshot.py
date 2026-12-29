"""Verify static JSON integrity and its values against shared NodeGround analysis."""
from __future__ import annotations

import argparse
import json
import math
from numbers import Integral, Real
from pathlib import Path

import pandas as pd

from cache_schema import LEADERBOARD_FIELDS, TIME_RESOURCES, primary_views

from nodeground.integrity import analysis_environment, dataframe_sha256, sha256, verify_reference
from nodeground.resources import resource_tables
from nodeground.results import prepare_results


def equal(actual, expected):
    if pd.isna(expected):
        return actual is None
    if (isinstance(actual, Real) and isinstance(expected, Real)
            and not isinstance(actual, Integral) and not isinstance(expected, Integral)):
        return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    return actual == expected


def verify(root):
    root = Path(root)
    snapshot = json.loads((root / "data/leaderboard.json").read_text())
    metadata = snapshot["metadata"]
    supplement = json.loads((root / "data/metrics.json").read_text())
    views = primary_views(json.loads((root / supplement["metric_views_files"]["primary"]).read_text())["views"])
    if len(views) != 12:
        raise ValueError("Primary comparison coverage is incomplete")
    reference = verify_reference()
    if metadata["code_fingerprint"] != analysis_environment()["code_sha256"]:
        raise ValueError("Use the recorded analysis source for validation")
    if metadata["source_fingerprint"] != reference["source_sha256"]:
        raise ValueError("Snapshot source differs from the installed reference")
    if metadata["source_revision"] != reference["source"]["revision"]:
        raise ValueError("Snapshot source revision differs from the installed reference")
    if (metadata["bundled_results_fingerprint"] != reference["sha256"]
            or metadata["input_files"] != reference["files"]):
        raise ValueError("Snapshot analysis inputs differ from the installed reference")
    rows = []
    for selection, filename in snapshot["dataset_results_files"].items():
        path = root / filename
        record = metadata["data_files"][filename]
        if sha256(path) != record["sha256"] or path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Dataset-detail checksum mismatch: {filename}")
        detail = json.loads(path.read_text())["dataset_results"]
        if len(detail) != record["rows"] or any(f"{row['mode']}:{row['label_ratio']}" != selection for row in detail):
            raise ValueError(f"Dataset-detail scope mismatch: {filename}")
        rows.extend(detail)
    indexed = {(row["mode"], row["label_ratio"], row["dataset"], row["config_id"]): row for row in rows}
    if len(rows) != 7344 or len(indexed) != len(rows):
        raise ValueError("Dataset-detail identities are incomplete or duplicated")
    resource_comparisons = 0
    score_comparisons = 0
    serialization_comparisons = 0
    for mode in ("full", "lite"):
        frame = prepare_results(mode=mode)
        cells, summaries = resource_tables(frame, mode=mode)
        for row in cells.to_dict("records"):
            if row["resource"] not in TIME_RESOURCES:
                continue
            actual = indexed[(mode, row["label_ratio"], row["dataset"], row["config_id"])]["resources"][row["resource"]]
            for field, value in actual.items():
                if not equal(value, row[field]):
                    raise ValueError(f"Resource value differs from shared analysis: {row['config_id']}:{row['resource']}:{field}")
                resource_comparisons += 1
        for key, group in frame.groupby(["label_ratio", "dataset", "config_id"], sort=True):
            actual = indexed[(mode, *key)]
            if actual["primary_metric"] != group.iloc[0].primary_metric:
                raise ValueError("Dataset task metric differs from shared analysis")
            observed = group["observed_auroc_test"] if group.iloc[0].primary_metric == "auroc" else group["observed_accuracy_test"]
            expected = {
                "effective_score": group.effective_primary_score.mean(),
                "observed_score": observed.mean() if observed.notna().all() else None,
                "valid_observed_indices": observed.notna().sum(),
                "required_indices": len(group),
                "performance_imputed_pct": 100 * group.performance_imputed.mean(),
                "failed_runs": group.status.ne("ok").sum(),
            }
            for field, value in expected.items():
                if not equal(actual[field], value):
                    raise ValueError(f"Dataset score differs from shared analysis: {key}:{field}")
                score_comparisons += 1
        for task in ("all", "binary", "multiclass"):
            selected_views = [view for view in views if view["mode"] == mode and view["task_type"] == task]
            board = pd.DataFrame([{key: row[key] for key in LEADERBOARD_FIELDS}
                                  for view in selected_views for row in view["leaderboard"]])
            expected_hash = metadata["analysis_tables"][f"{mode}:{task}"]["leaderboard_sha256"]
            if dataframe_sha256(board) != expected_hash:
                raise ValueError(f"Leaderboard values changed during JSON serialization: {mode}:{task}")
            selected = frame if task == "all" else frame[frame.task_type.eq(task)]
            if dataframe_sha256(selected) != metadata["analysis_tables"][f"{mode}:{task}"]["prepared_results_sha256"]:
                raise ValueError(f"Prepared analysis inputs differ: {mode}:{task}")
            if task == "all":
                expected_summary = summaries
            else:
                _, expected_summary = resource_tables(selected, mode=mode)
            summary_lookup = {(row["label_ratio"], row["config_id"], row["resource"]): row
                              for row in expected_summary.to_dict("records")}
            for view in selected_views:
                if len(view["leaderboard"]) != 36 or view["dataset_ids"] != sorted(selected.dataset.unique()):
                    raise ValueError(f"Leaderboard scope differs: {view['id']}")
                for row in view["leaderboard"]:
                    for resource, summary in row["resources"].items():
                        original = summary_lookup[(view["label_ratio"], row["config_id"], resource)]
                        for field, value in summary.items():
                            if not equal(value, original[field]):
                                raise ValueError(f"Resource summary differs: {view['id']}:{row['config_id']}:{resource}:{field}")
                            resource_comparisons += 1
            serialization_comparisons += len(board)
    return {
        "status": "passed", "source_revision": metadata["source_revision"],
        "code_fingerprint": metadata["code_fingerprint"],
        "datasets": len(snapshot["datasets"]), "configurations": len(snapshot["configurations"]),
        "views": len(views), "dataset_result_rows": len(rows),
        "resource_field_comparisons": resource_comparisons,
        "dataset_score_field_comparisons": score_comparisons,
        "leaderboard_serialized_rows": serialization_comparisons,
        "comparison_policy": "Float recomputations allow relative and absolute tolerances of 1e-12 for platform rounding; null, integer and string comparisons are exact. This does not change stored values.",
        "scope": "Verified stored resource cells/summaries and dataset scores against NodeGround, prepared input fingerprints and leaderboard serialization fingerprints. Elo and confidence intervals are checked as serialized cache values; no Elo refit, model executions or historical reproduction claim.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))
