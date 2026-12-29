"""Observed and matched-GCN resource costs with explicit measurement provenance."""
import numpy as np
import pandas as pd

from .protocol import FALLBACK, analysis_policy, protocol

MEMORY_FIELDS = {"fit": "fit_gpu_memory_bytes", "prediction": "prediction_gpu_memory_bytes"}
RESOURCE_COLUMNS = {
    "fit_seconds": ("effective_fit_seconds", "seconds", "fit_time_status"),
    "prediction_seconds": ("effective_prediction_seconds", "seconds", "prediction_time_status"),
    "workflow_seconds": ("effective_workflow_seconds", "seconds", "workflow_time_status"),
    "fit_peak_memory": ("effective_fit_gpu_memory_bytes", "bytes", "fit_memory_status"),
    "prediction_peak_memory": ("effective_prediction_gpu_memory_bytes", "bytes", "prediction_memory_status"),
    "workflow_peak_memory": ("effective_workflow_gpu_memory_bytes", "bytes", "workflow_memory_status"),
}


def prepare_memory(frame, fallback=None, *, baseline_results_sha256=None):
    """Preserve raw peaks and identify each agreed matched-GCN replacement."""
    frame = frame.copy()
    origins = frame.method.where(frame.source.eq("baseline"), frame.get("origin_method"))
    missing = analysis_policy()["historical_memory_omission"]
    historical = (frame.source.eq("baseline") & origins.isin(missing["methods"])
                  & (baseline_results_sha256 == missing["results_sha256"]))
    if "gpu_memory_applicable" not in frame or frame.gpu_memory_applicable.isna().any():
        raise ValueError("Results require gpu_memory_applicable")
    cpu = ~frame.gpu_memory_applicable.astype(bool)
    for phase, field in MEMORY_FIELDS.items():
        if field not in frame:
            frame[field] = np.nan
        observed = pd.to_numeric(frame[field], errors="raise")
        frame[f"observed_{field}"] = observed
        na = cpu | (origins.eq("graphany_arxiv") if phase == "fit" else False)
        omitted = historical & observed.eq(0) if phase == "fit" else pd.Series(False, index=frame.index)
        invalid = ~np.isfinite(observed) | observed.lt(0)
        if (frame.status.eq("ok") & ~na & invalid).any():
            raise ValueError(f"Successful run lacks valid CUDA peak: {field}")
        failed = frame.status.ne("ok") & ~na
        original_status = np.select(
            [na, failed, omitted, observed.eq(0)],
            ["not_applicable", "recorded_failure", "measurement_unavailable", "reported_zero"],
            default="observed")
        frame[f"{phase}_memory_measurement_status"] = original_status
        overlap = frame.get("performance_imputation_reason", pd.Series("", index=frame.index)).eq("pretraining_overlap")
        replace = ~na & (failed | overlap | omitted)
        effective = observed.mask(na)
        for index in frame.index[replace]:
            if fallback is None:
                raise ValueError("Matched GCN Default observations are required for memory replacement")
            row = frame.loc[index]
            matched = fallback.loc[(row.label_ratio, row.dataset, row["index"])]
            if not matched.get("gpu_memory_applicable", False):
                raise ValueError("GCN Default CUDA-memory fallback is not applicable")
            value = matched[field]
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"GCN Default memory fallback is incomplete: {field}")
            effective.loc[index] = value
        frame[f"effective_{field}"] = effective
        frame[f"{phase}_memory_imputed"] = replace
        frame[f"{phase}_memory_imputation_reason"] = np.select(
            [replace & overlap, replace & failed, replace & omitted],
            ["pretraining_overlap", "recorded_failure", "measurement_unavailable"], default="")
        frame[f"{phase}_memory_source"] = np.select(
            [na, replace], ["not_applicable", f"{FALLBACK}:{field}"], default=field)
        frame[f"{phase}_memory_status"] = np.where(replace, "imputed", original_status)
    fields = [f"effective_{field}" for field in MEMORY_FIELDS.values()]
    statuses = frame[["fit_memory_status", "prediction_memory_status"]]
    unavailable = statuses.isin(["recorded_failure", "measurement_unavailable"]).any(axis=1)
    frame["effective_workflow_gpu_memory_bytes"] = frame[fields].max(axis=1).mask(unavailable)
    frame["workflow_memory_imputed"] = frame.fit_memory_imputed | frame.prediction_memory_imputed
    frame["workflow_memory_status"] = np.select(
        [statuses.eq("not_applicable").all(axis=1),
         statuses.eq("recorded_failure").any(axis=1), unavailable,
         frame.workflow_memory_imputed,
         frame.effective_workflow_gpu_memory_bytes.eq(0)],
        ["not_applicable", "recorded_failure", "measurement_unavailable", "imputed", "reported_zero"],
        default="observed")
    measurement = frame[["fit_memory_measurement_status", "prediction_memory_measurement_status"]]
    frame["workflow_memory_measurement_status"] = np.select(
        [measurement.eq("not_applicable").all(axis=1), measurement.eq("recorded_failure").any(axis=1),
         measurement.eq("measurement_unavailable").any(axis=1)],
        ["not_applicable", "recorded_failure", "measurement_unavailable"], default="observed")
    frame["observed_workflow_gpu_memory_bytes"] = frame[
        [f"observed_{field}" for field in MEMORY_FIELDS.values()]].max(axis=1)
    frame["imputed"] = frame.get("imputed", False) | frame.workflow_memory_imputed
    return frame.drop(columns=list(MEMORY_FIELDS.values()))


def resource_tables(results, *, mode=None, resources=None):
    """Require all selected indices/datasets, with one shared fixed reference pool."""
    required = None if mode is None else len(protocol()["aggregation"]["indices_by_mode"][mode])
    references = set(protocol()["reference_configuration_ids"])
    resources = tuple(RESOURCE_COLUMNS if resources is None else resources)
    if (not resources or len(set(resources)) != len(resources)
            or not set(resources) <= set(RESOURCE_COLUMNS)):
        raise ValueError("Select distinct known resources")
    cells = []
    keys = ["label_ratio", "config_id", "family", "method", "variant", "dataset"]
    for identity, group in results.groupby(keys, sort=True):
        record = dict(zip(keys, identity))
        observed_indices = group["index"].nunique()
        if required is not None and observed_indices != required:
            raise ValueError(f"Incomplete resource cell: {identity}")
        for resource in resources:
            column, unit, status_column = RESOURCE_COLUMNS[resource]
            values = group[column]
            statuses = group.get(status_column, pd.Series("observed", index=group.index))
            measurement = group.get(status_column.replace("_status", "_measurement_status"), statuses)
            not_applicable = statuses.eq("not_applicable").all()
            status = ("not_applicable" if not_applicable else
                      "incomplete" if values.isna().any() else "ok")
            cells.append({**record, "resource": resource, "unit": unit,
                          "median_cost": float(values.median()) if status == "ok" else np.nan,
                          "valid_indices": int(values.notna().sum()),
                          "required_indices": observed_indices if required is None else required,
                          "imputed_indices": int(statuses.eq("imputed").sum()),
                          "measurement_unavailable_indices": int(measurement.eq("measurement_unavailable").sum()),
                          "failed_indices": int(group.status.ne("ok").sum()) if "status" in group else 0,
                          "status": status})
    cells = pd.DataFrame(cells)
    cells["reference_cost"] = np.nan
    cells["overhead_log2"] = np.nan
    cells["overhead_status"] = np.where(cells.status.eq("not_applicable"),
                                         "not_applicable", "incomplete_cost")
    for _, block in cells.groupby(["label_ratio", "dataset", "resource"]):
        pool = block[block.config_id.isin(references)]
        eligible = pool[pool.status.ne("not_applicable")]
        if (set(pool.config_id) != references or eligible.empty
                or not eligible.status.eq("ok").all()):
            condition, minimum = "incomplete_reference", np.nan
        else:
            minimum = eligible.median_cost.min()
            condition = "zero_reference" if minimum == 0 else "ok"
        applicable = block.index[block.status.eq("ok")]
        cells.loc[applicable, "reference_cost"] = minimum
        cells.loc[applicable, "overhead_status"] = condition
        if condition == "incomplete_reference":
            cells.loc[block.index[block.status.ne("not_applicable")], "overhead_status"] = condition
        if condition == "ok":
            positive = applicable[cells.loc[applicable, "median_cost"].gt(0)]
            cells.loc[positive, "overhead_log2"] = np.log2(cells.loc[positive, "median_cost"] / minimum)
            zero = applicable[cells.loc[applicable, "median_cost"].eq(0)]
            cells.loc[zero, "overhead_status"] = "zero_cost"
    summaries = []
    for identity, group in cells.groupby(keys[:-1] + ["resource", "unit"], sort=True):
        complete = group.status.eq("ok").all()
        overhead_complete = group.overhead_status.eq("ok").all()
        summaries.append({**dict(zip(keys[:-1] + ["resource", "unit"], identity)),
                          "datasets": len(group), "applicable_datasets": int(group.status.ne("not_applicable").sum()),
                          "valid_datasets": int(group.status.eq("ok").sum()),
                          "measurement_unavailable_datasets": int(group.measurement_unavailable_indices.gt(0).sum()),
                          "cost_complete": bool(complete),
                          "resource_imputed_pct": float(100 * group.imputed_indices.gt(0).mean()),
                          "run_imputed_pct": float(100 * group.imputed_indices.sum() / group.required_indices.sum()),
                          "median_dataset_cost": float(group.median_cost.median()) if complete else np.nan,
                          "mro_log2": float(group.overhead_log2.mean()) if overhead_complete else np.nan,
                          "overhead_valid_datasets": int(group.overhead_status.eq("ok").sum()),
                          "incomplete_reference_datasets": int(group.overhead_status.eq("incomplete_reference").sum()),
                          "zero_reference_datasets": int(group.overhead_status.eq("zero_reference").sum()),
                          "overhead_complete": bool(overhead_complete)})
    return cells, pd.DataFrame(summaries)
