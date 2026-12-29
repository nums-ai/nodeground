"""Read-only comparison with frozen HF final results and selected search trials."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .integrity import (
    analysis_environment, sha256, validate_output_directory, verify_reference, write_artifact_manifest,
)
from .package import load_package
from .paths import REFERENCE_ROOT
from .resources import resource_tables
from .results import load_baseline, prepare_results
from .protocol import analysis_policy, protocol
from .schema import METRICS

TRIAL_KEY = ["experiment_id", "family", "method", "dataset", "label_ratio", "index", "trial_id"]


def _json(value):
    return json.loads(value) if isinstance(value, str) and value.strip() else {}


def _metric(row, metric, partition, suffix):
    name = {recorded: name for name, recorded in METRICS.items()}.get(metric, metric)
    observation = row.get(f"{name}_{partition}_{suffix}", np.nan)
    return np.nan if observation is None or pd.isna(observation) else observation


def selected_trial_comparison(raw, trials):
    """Retain final and trial metrics side by side, without promoting trial scores."""
    selected = raw[raw.selected_trial_id.notna()].copy()
    selected["trial_id"] = selected.selected_trial_id.astype(int)
    wanted = pd.MultiIndex.from_frame(selected[TRIAL_KEY])
    trial_indices = pd.MultiIndex.from_frame(trials[TRIAL_KEY])
    candidates = trials.loc[trial_indices.isin(wanted)].copy()
    duplicates = candidates.duplicated(TRIAL_KEY, keep=False)
    if duplicates.any():
        raise ValueError("Selected trial identity is ambiguous")
    joined = selected.merge(candidates, on=TRIAL_KEY, how="left",
                            suffixes=("_final", "_trial"), indicator=True,
                            validate="many_to_one")
    counts = trials.groupby(TRIAL_KEY[:-1], dropna=False).size().rename("candidate_rows")
    joined = joined.merge(counts,
                          left_on=TRIAL_KEY[:-1], right_index=True, how="left", validate="many_to_one")
    records = []
    for row in joined.to_dict("records"):
        found = row["_merge"] == "both"
        selection = row["selection_metric_final"]
        selection_final = _metric(row, selection, "validation", "final")
        selection_trial = _metric(row, selection, "validation", "trial")
        params_equal = found and _json(row["hyperparameters_json_final"]) == _json(
            row.get("hyperparameters_json_trial"))
        primary = "rocauc" if row["task_type_final"] == "binary" else "acc"
        primary_final = _metric(row, primary, "test", "final")
        primary_trial = _metric(row, primary, "test", "trial")
        records.append({**{key: row[key] for key in TRIAL_KEY}, "variant": row["variant"],
                        "candidate_rows": row["candidate_rows"],
                        "final_status": row["status"],
                        "trial_found": found, "hyperparameters_equal": params_equal,
                        "selection_metric": selection, "selection_mode": row["selection_mode_final"],
                        "selection_validation_final": selection_final,
                        "selection_validation_trial": selection_trial,
                        "selection_validation_delta": selection_final - selection_trial,
                        "primary_metric": primary, "primary_test_final": primary_final,
                        "primary_test_trial": primary_trial,
                        "primary_test_delta": primary_final - primary_trial})
    columns = [*TRIAL_KEY, "variant", "candidate_rows", "final_status", "trial_found",
               "hyperparameters_equal", "selection_metric", "selection_mode",
               "selection_validation_final", "selection_validation_trial",
               "selection_validation_delta",
               "primary_metric", "primary_test_final", "primary_test_trial", "primary_test_delta"]
    return pd.DataFrame(records, columns=columns)


def audit_results(*, hf_results_root, output):
    root = Path(hf_results_root)
    output = validate_output_directory(output, kind="audit")
    reference = verify_reference()
    interpretation = protocol()["result_interpretation"]
    paths = {name: root / f"{name}.parquet" for name in ("results", "trials")}
    inputs = {}
    environment = analysis_environment()
    for name, path in paths.items():
        actual = sha256(path)
        if actual != interpretation[f"{name}_sha256"]:
            raise ValueError(f"HF {name}-v1 source checksum mismatch")
        inputs[name] = {"sha256": actual, "name": path.name,
                        "revision": reference["source"]["revision"]}
    package = load_package(root)
    raw, trials = package.results, package.trials
    bundled = load_baseline()
    if sha256(REFERENCE_ROOT / "results.parquet") != inputs["results"]["sha256"]:
        raise ValueError("HF and bundled final-result files differ")
    selected = selected_trial_comparison(raw, trials)
    cells, summary = resource_tables(prepare_results(baseline=bundled), mode="full")
    output.mkdir(parents=True, exist_ok=True)
    tables = {"selected-trial-comparison.csv": selected, "resource-cells.csv": cells,
              "resource-summary.csv": summary}
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    successful = selected[selected.final_status.eq("ok") & selected.trial_found]
    counts = {"final_rows": len(raw), "trial_rows": len(trials),
              "final_rows_without_selected_trial": int(raw.selected_trial_id.isna().sum()),
              "selected_final_rows": len(selected),
              "missing_selected_trials": int((~selected.trial_found).sum()),
              "parameter_differences": int((selected.trial_found & ~selected.hyperparameters_equal).sum()),
              "successful_validation_or_primary_test_differences_gt_0_01": int(
                  (successful.primary_test_delta.abs().gt(.01)
                   | successful.selection_validation_delta.abs().gt(.01)).sum()),
              "successful_primary_test_differences_gt_1e-12": int(successful.primary_test_delta.abs().gt(1e-12).sum()),
              "successful_primary_test_differences_gt_0_01": int(successful.primary_test_delta.abs().gt(.01).sum())}
    metadata = {"schema_version": "nodeground.audit.v1", "inputs": inputs,
                "analysis_protocol": analysis_policy()["id"], "analysis_policy": analysis_policy(),
                "bundled_inputs": reference, "analysis_environment": environment,
                "counts": counts, "interpretation": interpretation,
                "selection_audit_scope": "Join recorded selected_trial_id and compare parameters, validation and test metrics. Missing IDs do not establish that a search was run; this audit does not infer best-trial selection or historical rerun provenance.",
                "outcome": "verified"}
    for name, path in paths.items():
        if sha256(path) != inputs[name]["sha256"]:
            raise ValueError(f"Source changed during audit: {name}")
    if analysis_environment()["code_sha256"] != environment["code_sha256"]:
        raise ValueError("Analysis code changed during audit")
    write_artifact_manifest(output, "audit.json", metadata, [output / name for name in tables])
    return metadata
