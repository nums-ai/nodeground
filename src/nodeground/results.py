"""One run table for baseline observations, local observations and imputation."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import REFERENCE_ROOT
from .integrity import sha256, verify_reference
from .models.registry import FAMILY_LABELS, get_method_specs
from .dataset_metadata import dataset_metadata
from .protocol import FALLBACK, RATIOS, analysis_policy, protocol
from .schema import COSTS, SCORES, TIME_FIELDS, validate_metric_ranges

KEY = ["method", "variant", "label_ratio", "dataset", "index"]

def load_baseline():
    path = REFERENCE_ROOT / "results.parquet"
    manifest = verify_reference()
    frame = pd.read_parquet(path)
    if len(frame) != manifest["rows"]:
        raise ValueError("Bundled baseline row count mismatch")
    frame.attrs["results_sha256"] = manifest["sha256"]
    return frame

def read_results(path, *, require_complete=False):
    """Read final observations through the common package validator."""
    from .package import load_package

    path = Path(path)
    if path.is_file() and path.name != "results.parquet":
        raise ValueError("Select a result package directory or its results.parquet")
    package = load_package(path.parent if path.is_file() else path, require_complete=require_complete)
    frame = package.results.copy()
    frame.attrs["input_artifact"] = package_input(package)
    return frame


def read_experiments(paths, *, require_complete=False):
    """Read report inputs with the same package identities for one or many runs."""
    frames = [read_results(path, require_complete=require_complete) for path in paths]
    if not frames:
        return None
    frame = pd.concat(frames, ignore_index=True)
    frame.attrs["input_artifact"] = {"packages": [f.attrs["input_artifact"] for f in frames]}
    return frame


def package_input(package):
    return {"schema_version": package.manifest["schema_version"],
            "experiment_id": package.manifest["experiment_id"],
            "status": package.manifest["status"],
            "scope": package.manifest["request"]["scope"],
            "request_sha256": package.manifest["request_sha256"],
            "manifest_sha256": sha256(package.root / "manifest.json"),
            "files": package.manifest["files"]}


def _input_packages(user):
    artifact = {} if user is None else user.attrs.get("input_artifact", {})
    return artifact.get("packages", [artifact] if artifact else [])


def _package_rows(frame, package):
    return frame[frame.experiment_id.eq(package["experiment_id"])
                 & frame.method.isin(package["scope"]["methods"])]


def report_scope(user=None, *, baseline=None, mode=None, datasets=None, ratios=None):
    """Resolve omitted options from complete packages and verify every requested model."""
    local_packages = _input_packages(user)
    owners = set()
    for package in local_packages:
        for method in package["scope"]["methods"]:
            identity = (package["experiment_id"], method)
            if identity in owners:
                raise ValueError(
                    f"Multiple input packages claim experiment/model {identity}. "
                    "Pass each package once and use distinct --experiment IDs for separate runs."
                )
            owners.add(identity)
    inputs = [(user, package) for package in local_packages]
    inputs.extend((baseline, package) for package in _input_packages(baseline))
    packages = [package for _, package in inputs]
    inferred = [name for name, value in (("mode", mode), ("datasets", datasets), ("ratios", ratios))
                if value is None]
    partial = [(frame, p) for frame, p in inputs if p["status"] == "partial"]
    if partial and inferred:
        summaries = []
        for frame, package in partial:
            recorded = _package_rows(frame, package)
            counts = recorded.groupby("method").size()
            methods = ", ".join(f"{method}={counts.get(method, 0)} rows"
                                for method in package["scope"]["methods"])
            summaries.append(f"{package['experiment_id']}: {methods}; "
                             f"recorded datasets={sorted(recorded.dataset.unique())}, "
                             f"ratios={sorted(recorded.label_ratio.unique())}, "
                             f"indices={sorted(int(index) for index in recorded['index'].unique())}")
        coverage = "; ".join(summaries)
        raise ValueError("Partial packages require explicit --mode, --datasets and --ratios; "
                         f"completed coverage: {coverage}. Only fully attempted selected cells can be compared.")
    if packages:
        common = {
            name: set.intersection(*(set(p["scope"][name]) for p in packages))
            for name in ("datasets", "ratios", "indices")
        }
        if mode is None:
            if set(range(5)) <= common["indices"]:
                mode = "full"
            elif 0 in common["indices"]:
                mode = "lite"
            else:
                raise ValueError("Packages have no common Lite (index 0) or Full (indices 0–4) scope. "
                                 "Choose packages with matching completed indices.")
        if datasets is None:
            datasets = sorted(common["datasets"])
        if ratios is None:
            ratios = [ratio for ratio in RATIOS if ratio in common["ratios"]]
    mode = "full" if mode is None else mode
    if mode not in {"lite", "full"}:
        raise ValueError("mode must be lite or full")
    datasets = list(protocol()["datasets"] if datasets is None else datasets)
    ratios = list(RATIOS if ratios is None else ratios)
    if not datasets or not ratios:
        raise ValueError("Packages have no common dataset/label-ratio scope. "
                         "Choose packages with matching completed coverage.")
    if len(set(ratios)) != len(ratios) or not set(ratios) <= set(RATIOS):
        raise ValueError("Unknown or duplicate label ratio")
    if len(set(datasets)) != len(datasets) or not set(datasets) <= set(protocol()["datasets"]):
        raise ValueError("Unknown or duplicate dataset selection")
    indices = list(protocol()["aggregation"]["indices_by_mode"][mode])
    if packages:
        from itertools import product

        for frame, package in inputs:
            recorded = _package_rows(frame, package)
            observed = set(recorded[["experiment_id", "method", "variant", "dataset", "label_ratio", "index"]]
                           .itertuples(index=False, name=None))
            wanted = {
                (package["experiment_id"], method, variant, dataset, ratio, index)
                for method in package["scope"]["methods"]
                for variant, dataset, ratio, index in product(
                    package["scope"]["variants"][method], datasets, ratios, indices)
            }
            missing = wanted - observed
            if missing:
                example = sorted(missing)[0]
                raise ValueError(f"Incomplete evaluation {package['experiment_id']}: "
                                 f"{len(missing)} selected cells were not attempted; first missing={example}. "
                                 "Choose completed --mode/--datasets/--ratios; explicit scope is never narrowed.")
    return {"mode": mode, "datasets": datasets, "ratios": ratios, "indices": indices,
            "inferred": inferred if packages else []}


def _analysis_input(frame, *, baseline=False):
    """Namespace experiments for comparison without changing persisted IDs."""
    validate_metric_ranges(frame)
    frame = frame.copy()
    if "family" in frame and not frame.family.isin(FAMILY_LABELS).all():
        raise ValueError("Family must be foundation or supervised")
    if "display_name" in frame:
        builtin = pd.Series(baseline, index=frame.index)
        if "source" in frame:
            builtin |= frame.source.isin(("baseline", "native"))
        names = {spec.canonical_name: spec.display_name for spec in get_method_specs()}
        registered = builtin & frame.method.isin(names)
        frame.loc[registered, "display_name"] = frame.loc[registered, "method"].map(names)
    if "experiment_id" in frame:
        if frame.experiment_id.isna().any() or frame.experiment_id.eq("").any():
            raise ValueError("Result rows require experiment_id")
        if not baseline:
            for field in ("method", "experiment_id"):
                if not frame[field].map(lambda value: isinstance(value, str) and re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9_-]*", value) is not None).all():
                    raise ValueError(f"Invalid result {field}: use letters, digits, underscores or hyphens")
        frame["origin_method"] = frame.method
        if baseline:
            if frame.experiment_id.nunique() != 1:
                raise ValueError("Select one baseline experiment")
            frame["source"] = "baseline"
            frame["model_selector"] = frame.method
        else:
            frame["model_selector"] = frame.origin_method + "@" + frame.experiment_id
            frame["method"] = "run_" + frame.model_selector
            frame["display_name"] = frame.display_name + " [" + frame.experiment_id + "]"
    elif baseline:
        frame["source"] = "baseline"
        frame["model_selector"] = frame.method
    else:
        frame["model_selector"] = frame.method
    # Keep candidate settings in packages; report only scalar observations.
    frame = frame.drop(columns=[c for c in frame if c.endswith("_json")])
    for name in [*SCORES, *TIME_FIELDS, "fit_gpu_memory_bytes",
                 "prediction_gpu_memory_bytes", "num_parameters", "seed",
                 "selected_trial_id"]:
        if name in frame:
            frame[name] = pd.to_numeric(frame[name], errors="raise").astype("float64")
    return frame

def validate_timing(frame):
    """Require stored workflow observations to match their recorded phase sum."""
    missing = set(TIME_FIELDS) - set(frame)
    if missing:
        raise ValueError(f"Missing timing columns: {sorted(missing)}")
    for field in TIME_FIELDS:
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    successful = frame.loc[frame.status.eq("ok"), COSTS].to_numpy(dtype=float)
    if not np.isfinite(successful).all() or (successful < 0).any():
        raise ValueError("Successful run lacks valid phase times")
    expected = frame.fit_seconds + frame.prediction_seconds
    same = np.isclose(frame.workflow_seconds, expected, rtol=1e-12, atol=1e-12,
                      equal_nan=True)
    if not same.all():
        index = frame.index[np.flatnonzero(~same)[0]]
        identity = tuple(frame.loc[index, KEY]) if set(KEY) <= set(frame) else index
        raise ValueError("workflow_seconds must equal fit_seconds + prediction_seconds: "
                         f"{identity}")
    return frame


def prepare_results(user=None, *, baseline=None, mode=None, ratios=None, datasets=None):
    scope = report_scope(user, baseline=baseline, mode=mode, ratios=ratios, datasets=datasets)
    datasets, ratios, indices = (scope[name] for name in ("datasets", "ratios", "indices"))
    raw = _analysis_input(load_baseline() if baseline is None else baseline, baseline=True)
    baseline_digest = raw.attrs.get("results_sha256")
    artifact = raw.attrs.get("input_artifact", {})
    if artifact:
        baseline_digest = artifact["files"]["results.parquet"]["sha256"]
    if user is not None:
        required = set(KEY + ["family", "display_name", "status"])
        if not required <= set(user):
            raise ValueError(f"Missing user columns: {sorted(required-set(user))}")
        user = _analysis_input(user)
        if user.empty or user[list(required)].isna().any().any():
            raise ValueError("User results must contain non-null run identities")
        user["index"] = pd.to_numeric(user["index"], errors="raise")
        if not user["index"].isin(range(5)).all():
            raise ValueError("Experimental index must be an integer from 0 to 4")
        user["index"] = user["index"].astype(int)
        if not user.label_ratio.isin(RATIOS).all():
            raise ValueError("Unknown user label ratio")
        if not user.dataset.isin(protocol()["datasets"]).all():
            raise ValueError("Unknown dataset")
        selected = user[user.label_ratio.isin(ratios) & user["index"].isin(indices)
                        & user.dataset.isin(datasets)]
        if set(user.method) != set(selected.method):
            raise ValueError("Incomplete evaluation: a user method has no runs for the requested mode/ratios")
        if set(user.method) & set(raw.method):
            raise ValueError("Local method IDs must not replace baseline IDs")
        if not set(user.status) <= {"ok", "oom", "runtime_failure", "cuda_failure", "timeout"}:
            raise ValueError("Unknown status or unattempted run")
        native = user.get("source", pd.Series("user", index=user.index)).eq("native")
        custom = user.get("source", pd.Series("user", index=user.index)).eq("user")
        origins = user.get("origin_method", user.method)
        reserved = set(origins[custom]) & {spec.canonical_name for spec in get_method_specs()}
        if reserved:
            raise ValueError(f"Custom model IDs must not reuse built-in IDs: {sorted(reserved)}. "
                             "Choose a new --method ID.")
        if native.any():
            if not {"origin_method", "experiment_id"} <= set(user):
                raise ValueError("Native rows require origin_method and experiment_id")
            from .models.registry import get_method_spec
            for row in user[native].itertuples():
                if (not isinstance(row.experiment_id, str) or not row.experiment_id
                        or row.method != f"run_{row.origin_method}@{row.experiment_id}"
                        or get_method_spec(row.origin_method).canonical_name != row.origin_method
                        or get_method_spec(row.origin_method).family != row.family):
                    raise ValueError("Invalid native experiment identity")
                if row.variant not in ({"canonical"} if row.family == "foundation" else {"default", "hp_tuned"}):
                    raise ValueError("Native variant does not match the method family")
        for row in user.loc[~native].itertuples():
            allowed = {"canonical"} if row.family == "foundation" else {"default", "hp_tuned"}
            if row.variant not in allowed:
                raise ValueError("User variant does not match the method family")
        if (user.groupby("display_name").method.nunique().gt(1).any()
                or set(user.display_name) & set(raw.display_name)):
            raise ValueError("Display names must be unique across local and baseline methods")
        for _, group in user.groupby("method"):
            if group[["display_name", "family"]].drop_duplicates().shape[0] != 1:
                raise ValueError("A method must have one name and family")
        user["source"] = np.where(native, "native", "user")
        raw = pd.concat([raw, user], ignore_index=True)
    raw = raw[raw.label_ratio.isin(ratios) & raw["index"].isin(indices)
              & raw.dataset.isin(datasets)].copy()
    if raw.duplicated(KEY).any():
        raise ValueError("Duplicate result identity")
    expected = len(datasets) * len(indices) * len(ratios)
    for identity, group in raw.groupby(["method", "variant"]):
        if len(group) != expected:
            raise ValueError(f"Incomplete evaluation {identity}: {len(group)}/{expected}. Record failures explicitly; unattempted runs are not imputed.")
    raw["config_id"] = raw.family + "/" + raw.method + "/" + raw.variant
    references = set(protocol()["reference_configuration_ids"])
    baseline_configs = set(raw.loc[raw.source.eq("baseline"), "config_id"])
    if not references <= baseline_configs:
        raise ValueError("Baseline package lacks fixed overhead reference configurations: "
                         f"{sorted(references - baseline_configs)}. "
                         "Use --results for local model runs; a baseline must include the fixed reference pool.")
    validate_timing(raw)
    for c in SCORES:
        if c not in raw:
            raw[c] = np.nan
        raw[c] = pd.to_numeric(raw[c], errors="raise")
    metadata = dataset_metadata()
    raw["task_type"] = raw.dataset.map(metadata.set_index("dataset").num_classes).map(lambda n: "binary" if n == 2 else "multiclass")
    raw["primary_metric"] = np.where(raw.task_type.eq("binary"), "auroc", "accuracy")
    raw["primary_score"] = np.where(raw.task_type.eq("binary"), raw.auroc_test, raw.accuracy_test)
    fallback = raw[raw.config_id.eq(FALLBACK)].set_index(["label_ratio", "dataset", "index"])
    if len(fallback) != expected or not fallback.status.eq("ok").all():
        raise ValueError("GCN Default fallback is incomplete")
    original = raw.copy()
    raw["performance_imputed"] = False
    raw["cost_imputed"] = False
    raw["cost_imputation_reason"] = ""
    raw["performance_imputation_reason"] = ""
    raw["imputation_source"] = ""
    for i, row in raw.iterrows():
        origin = row.method if row.source == "baseline" else row.get("origin_method")
        overlap = origin in {"gvt", "graphany_arxiv"} and row.dataset == "ogbn_arxiv"
        if row.status == "not_attempted":
            raise ValueError("Unattempted runs cannot be treated as failures")
        fb = fallback.loc[(row.label_ratio, row.dataset, row["index"])]
        required_metrics = (
            ["accuracy_test", "auroc_test", "class1_precision_test", "binary_cross_entropy_test"]
            if row.task_type == "binary"
            else ["accuracy_test", "macro_f1_test", "cross_entropy_test"]
        )
        if (row.status == "ok"
                and not np.isfinite(row[required_metrics].to_numpy(dtype=float)).all()):
            raise ValueError(f"Successful run lacks required metrics: {tuple(row[k] for k in KEY)}")
        if overlap or row.status != "ok":
            fields = SCORES + ["primary_score"] + TIME_FIELDS
            raw.loc[i, fields] = fb[fields].to_numpy()
            raw.at[i, "performance_imputed"] = True
            raw.at[i, "cost_imputed"] = True
            reason = "pretraining_overlap" if overlap else "recorded_failure"
            raw.at[i, "performance_imputation_reason"] = reason
            raw.at[i, "cost_imputation_reason"] = reason
            raw.at[i, "imputation_source"] = FALLBACK
        if not np.isfinite(raw.loc[i, required_metrics].to_numpy(dtype=float)).all():
            raise ValueError(f"Successful run lacks required metrics: {tuple(row[k] for k in KEY)}")
    for c in SCORES + TIME_FIELDS + ["primary_score"]:
        raw[f"observed_{c}"] = original[c]
    if not (raw.loc[raw.status.eq("ok"), "workflow_seconds"] > 0).all():
        raise ValueError("Workflow costs must be positive")
    for field in TIME_FIELDS:
        raw[field.removesuffix("_seconds") + "_time_status"] = np.where(
            raw.cost_imputed, "imputed", "observed")
    raw["imputed"] = raw.performance_imputed
    from .resources import prepare_memory
    raw = prepare_memory(raw, fallback, baseline_results_sha256=baseline_digest)
    raw = raw.rename(columns={field: f"effective_{field}" for field in SCORES + TIME_FIELDS + ["primary_score"]})
    raw = raw.merge(metadata[[c for c in metadata if c == "dataset" or c not in raw]], on="dataset", validate="many_to_one")
    raw = raw.sort_values(KEY).reset_index(drop=True)
    raw.attrs["evaluation_scope"] = scope
    raw.attrs["analysis_protocol"] = analysis_policy()["id"]
    return raw
