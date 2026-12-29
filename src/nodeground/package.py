"""The common, verifiable v1 package for observed benchmark results."""

from __future__ import annotations

import hashlib
import json
import re
from itertools import product
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .integrity import sha256
from .schema import SCORES, TIME_FIELDS, validate_metric_ranges
from .protocol import protocol

SCHEMA_VERSION = "nodeground.package.v1"
CELL_KEY = ["experiment_id", "method", "label_ratio", "dataset", "index"]
RESULT_KEY = [*CELL_KEY, "variant"]
TRIAL_KEY = [*CELL_KEY, "trial_id"]
IDENTITY_COLUMNS = [
    "experiment_id", "method", "display_name", "family", "dataset", "label_ratio", "index",
    "seed", "source", "task_type",
]
OBSERVED_COLUMNS = [
    "selection_metric", "selection_mode",
]
JSON_COLUMNS = ["hyperparameters_json"]
RESULT_COLUMNS = [
    *IDENTITY_COLUMNS, "status", "failure_reason", "variant", "selected_trial_id",
    *SCORES, *TIME_FIELDS, "fit_gpu_memory_bytes", "prediction_gpu_memory_bytes",
    "num_parameters", "gpu_memory_applicable", *OBSERVED_COLUMNS, *JSON_COLUMNS,
]
TRIAL_COLUMNS = [
    *IDENTITY_COLUMNS, "trial_id", "selected", *SCORES, *OBSERVED_COLUMNS, *JSON_COLUMNS,
]
FLOAT_COLUMNS = [*SCORES, *TIME_FIELDS]
INTEGER_COLUMNS = [
    "index", "seed", "selected_trial_id", "trial_id",
    "fit_gpu_memory_bytes", "prediction_gpu_memory_bytes", "num_parameters",
]
BOOLEAN_COLUMNS = ["selected", "gpu_memory_applicable"]
FILE_NAMES = ("results.parquet", "trials.parquet")


@dataclass(frozen=True)
class Package:
    root: Path
    manifest: dict[str, Any]
    results: pd.DataFrame
    trials: pd.DataFrame


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def request_fingerprint(request: dict[str, Any]) -> str:
    """Hash the exact request using canonical JSON, independent of key order."""
    if not isinstance(request, dict):
        raise ValueError("Package request must be a JSON object")
    return hashlib.sha256(_json(request).encode("utf-8")).hexdigest()




def _normalize(records, *, columns, experiment_id: str) -> pd.DataFrame:
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    forbidden = {"train_time", "inference_time", "fit_time_sec", "prediction_time_sec",
                 "candidate_fit_time", "candidate_evaluation_time"} & set(frame)
    if forbidden:
        raise ValueError(f"Nonstandard timing columns: {sorted(forbidden)}")
    unknown = [column for column in frame if column not in columns]
    if unknown:
        raise ValueError(f"Unknown package columns: {sorted(unknown)}")
    required = ["method", "display_name", "family", "dataset", "label_ratio", "index", "source"]
    required += (["variant", "status", "gpu_memory_applicable"]
                 if "variant" in columns else ["trial_id"])
    if not frame.empty and not set(required) <= set(frame):
        raise ValueError(f"Missing package identities: {sorted(set(required) - set(frame))}")
    if "experiment_id" not in frame:
        frame["experiment_id"] = experiment_id
    for column in columns:
        if column not in frame:
            frame[column] = None
    frame = frame.loc[:, columns].copy()
    for column in columns:
        if column in FLOAT_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
        elif column in INTEGER_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype("Int64")
        elif column in BOOLEAN_COLUMNS:
            frame[column] = frame[column].astype("boolean")
        else:
            frame[column] = frame[column].astype("string")
    return frame



def _validate_scope(request, experiment_id):
    if not isinstance(experiment_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*", experiment_id
    ):
        raise ValueError("Invalid package experiment_id")
    scope = request.get("scope")
    keys = {"methods", "datasets", "ratios", "indices", "variants"}
    if not isinstance(scope, dict) or set(scope) != keys:
        raise ValueError("Package request requires an explicit canonical scope")
    for name in ("methods", "datasets", "ratios", "indices"):
        values = scope[name]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"Scope {name} must be a nonempty unique list")
    if not all(isinstance(value, str) and value for name in ("methods", "datasets", "ratios")
               for value in scope[name]):
        raise ValueError("Scope identities must be nonempty strings")
    if not set(scope["ratios"]) <= {"10-10-80", "50-25-25"}:
        raise ValueError("Unknown scope ratio")
    if not all(isinstance(value, int) and not isinstance(value, bool) and value in range(5)
               for value in scope["indices"]):
        raise ValueError("Scope indices must be integers from zero to four")
    from .models.registry import get_method_spec

    datasets = protocol()["datasets"]
    if not set(scope["datasets"]) <= set(datasets):
        raise ValueError("Unknown scope dataset")
    variants = scope["variants"]
    if not isinstance(variants, dict) or set(variants) != set(scope["methods"]):
        raise ValueError("Scope variants must describe every canonical method")
    expected = []
    for method in scope["methods"]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", method):
            raise ValueError("Scope requires canonical model IDs")
        values = variants[method]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError("Scope variants must be nonempty unique lists")
        allowed = {"canonical", "default", "hp_tuned"}
        try:
            spec = get_method_spec(method)
        except ValueError:
            spec = None
        if spec is not None:
            allowed = {"canonical"} if spec.family == "foundation" else {"default", "hp_tuned"}
        if not set(values) <= allowed:
            raise ValueError("Scope variant does not match its method family")
        expected.extend(
            (experiment_id, method, ratio, dataset, index, variant)
            for ratio, dataset, index, variant in product(
                scope["ratios"], scope["datasets"], scope["indices"], values
            )
        )
    return pd.MultiIndex.from_tuples(expected, names=RESULT_KEY)


def _validate_dtypes(frame, columns):
    for column in columns:
        dtype = frame[column].dtype
        expected = ("float64" if column in FLOAT_COLUMNS else
                    "Int64" if column in INTEGER_COLUMNS else
                    "boolean" if column in BOOLEAN_COLUMNS else "string")
        if str(dtype) != expected:
            raise ValueError(f"Nonstandard package dtype for {column}: {dtype}, expected {expected}")


def _validate_frame(frame, *, columns, key, experiment_id, trials=False):
    if list(frame.columns) != columns:
        raise ValueError("Package columns do not match nodeground.package.v1")
    _validate_dtypes(frame, columns)
    if frame.empty:
        return
    identities = ["experiment_id", "method", "display_name", "family", "dataset", "label_ratio",
                  "index", "source"] + (["trial_id"] if trials else
                                        ["variant", "status", "gpu_memory_applicable"])
    if frame[identities].isna().any().any():
        raise ValueError("Package identities must be recorded and non-null")
    text_identities = [name for name in identities
                       if name not in [*INTEGER_COLUMNS, *BOOLEAN_COLUMNS]]
    if frame[text_identities].eq("").any().any():
        raise ValueError("Package identities must be nonempty")
    if not frame.experiment_id.eq(experiment_id).all():
        raise ValueError("Result experiment_id differs from its package")
    if not frame["index"].isin(range(5)).all():
        raise ValueError("Experimental index must be an integer from 0 to 4")
    if not frame.label_ratio.isin(("10-10-80", "50-25-25")).all():
        raise ValueError("Unknown package label ratio")
    from .models.registry import FAMILY_LABELS

    if not frame.family.isin(FAMILY_LABELS).all():
        raise ValueError("Unknown package method family")
    if not frame.source.isin(("baseline", "native", "user")).all():
        raise ValueError("Unknown package source")
    if frame.duplicated(key).any():
        raise ValueError("Duplicate trial identity" if trials else "Duplicate result identity")
    if not frame.method.str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*").all():
        raise ValueError("Invalid canonical method ID")
    from .models.registry import get_method_spec

    for method, family, source in frame[["method", "family", "source"]].drop_duplicates().itertuples(index=False):
        try:
            spec = get_method_spec(method)
        except ValueError:
            if source != "user":
                raise
            continue
        if spec.family != family:
            raise ValueError("Canonical method identity does not match the registry")
    for _, group in frame.groupby("method", sort=False):
        if len(group[["display_name", "family"]].drop_duplicates()) != 1:
            raise ValueError("A method must have one display name and family")
    for column in [name for name in FLOAT_COLUMNS if name in frame]:
        values = frame[column].to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"Nonfinite observed value: {column}")
    validate_metric_ranges(frame)
    for column in [name for name in INTEGER_COLUMNS if name in frame]:
        if column != "index" and frame[column].dropna().lt(0).any():
            raise ValueError(f"Negative observed value: {column}")
    for column in JSON_COLUMNS:
        for value in frame[column].dropna().unique():
            if value:
                json.loads(value)
    if trials:
        if frame.trial_id.lt(1).any():
            raise ValueError("Trial IDs start at one")
        return
    if not frame.status.isin(("ok", "oom", "runtime_failure", "cuda_failure", "timeout")).all():
        raise ValueError("Unknown result status")
    if frame.loc[~frame.gpu_memory_applicable,
                 ["fit_gpu_memory_bytes", "prediction_gpu_memory_bytes"]].notna().any().any():
        raise ValueError("CPU results cannot record CUDA memory")
    for family, group in frame.groupby("family", sort=False):
        allowed = ("canonical",) if family == "foundation" else ("default", "hp_tuned")
        if not group.variant.isin(allowed).all():
            raise ValueError("Result variant does not match the method family")
    times = frame[TIME_FIELDS].to_numpy(dtype=float)
    if np.any(times[np.isfinite(times)] < 0):
        raise ValueError("Observed time cannot be negative")
    if not np.isclose(times[:, 2], times[:, 0] + times[:, 1],
                      rtol=1e-12, atol=1e-12, equal_nan=True).all():
        raise ValueError("workflow_seconds must equal fit_seconds + prediction_seconds")


def _validate_tables(results, trials, *, experiment_id, status, request):
    expected = _validate_scope(request, experiment_id)
    _validate_frame(results, columns=RESULT_COLUMNS, key=RESULT_KEY,
                    experiment_id=experiment_id)
    _validate_frame(trials, columns=TRIAL_COLUMNS, key=TRIAL_KEY,
                    experiment_id=experiment_id, trials=True)
    if "family" in request:
        from .models.registry import FAMILY_LABELS

        family = request["family"]
        if not isinstance(family, str) or family not in FAMILY_LABELS:
            raise ValueError("Unknown package request family")
        for frame in (results, trials):
            if not frame.family.eq(family).all():
                raise ValueError("Package request family differs from its recorded method family")
    observed_results = pd.MultiIndex.from_frame(results[RESULT_KEY])
    if not observed_results.isin(expected).all():
        raise ValueError("Results contain cells outside the requested scope")
    if status == "complete" and not expected.isin(observed_results).all():
        raise ValueError("Complete package is missing requested result cells")
    expected_cells = expected.droplevel("variant").unique()
    trial_cells = pd.MultiIndex.from_frame(trials[CELL_KEY].drop_duplicates())
    if not trial_cells.isin(expected_cells).all():
        raise ValueError("Trials contain cells outside the requested scope")
    if results.empty and trials.empty:
        return
    observed = trials.set_index(TRIAL_KEY).index
    linked = results.dropna(subset=["selected_trial_id"])
    if not linked.empty:
        selected = linked[CELL_KEY].copy()
        selected["trial_id"] = linked.selected_trial_id
        wanted = pd.MultiIndex.from_frame(selected[TRIAL_KEY])
        if not wanted.isin(observed).all():
            raise ValueError("Selected trial link is missing from the recorded trials")


def write_package(root, results, trials, *, experiment_id, request,
                  status="complete", metadata=None) -> Package:
    """Validate the package before writing tables, then publish its manifest."""
    if not isinstance(experiment_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*", experiment_id
    ):
        raise ValueError("Invalid package experiment_id")
    if status not in ("complete", "partial"):
        raise ValueError("Package status must be complete or partial")
    fingerprint = request_fingerprint(request)
    metadata = json.loads(_json(metadata or {}))
    results = _normalize(results, columns=RESULT_COLUMNS, experiment_id=experiment_id)
    trials = _normalize(trials, columns=TRIAL_COLUMNS, experiment_id=experiment_id)
    _validate_tables(results, trials, experiment_id=experiment_id, status=status, request=request)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for filename, frame in zip(FILE_NAMES, (results, trials)):
        pending = root / (filename + ".pending")
        frame.to_parquet(pending, index=False)
        path = root / filename
        pending.replace(path)
        files[filename] = {"sha256": sha256(path), "size_bytes": path.stat().st_size,
                           "rows": len(frame)}
    manifest = {
        "schema_version": SCHEMA_VERSION, "experiment_id": experiment_id, "status": status,
        "request": json.loads(_json(request)), "request_sha256": fingerprint,
        "files": files, "metadata": metadata,
    }
    pending = root / "manifest.json.pending"
    pending.write_text(_json(manifest) + "\n", encoding="utf-8")
    pending.replace(root / "manifest.json")
    return Package(root, manifest, results, trials)


def load_package(root, *, require_complete=False, expected_request=None) -> Package:
    """Verify recorded package bytes and validate the common result schema."""
    root = Path(root).resolve()
    path = root / "manifest.json"
    if not path.is_file():
        raise ValueError("A common package requires manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Package manifest must be an object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported package schema")
    if manifest.get("status") not in ("complete", "partial"):
        raise ValueError("Unknown package status")
    if require_complete and manifest["status"] != "complete":
        raise ValueError("Package is partial; a complete package is required")
    request = manifest.get("request")
    if request_fingerprint(request) != manifest.get("request_sha256"):
        raise ValueError("Package request fingerprint mismatch")
    if expected_request is not None and request_fingerprint(expected_request) != manifest["request_sha256"]:
        raise ValueError("Package request differs from the expected configuration")
    files = manifest.get("files", {})
    if not isinstance(files, dict) or set(files) != set(FILE_NAMES):
        raise ValueError("Package must record results.parquet and trials.parquet")
    tables = []
    for filename in FILE_NAMES:
        file = root / filename
        record = files[filename]
        if not isinstance(record, dict):
            raise ValueError(f"Package file record must be an object: {filename}")
        if not file.is_file() or file.stat().st_size != record.get("size_bytes") or sha256(file) != record.get("sha256"):
            raise ValueError(f"Package file checksum or size mismatch: {filename}")
        frame = pd.read_parquet(file)
        if len(frame) != record.get("rows"):
            raise ValueError(f"Package row count mismatch: {filename}")
        tables.append(frame)
    results, trials = tables
    _validate_tables(results, trials, experiment_id=manifest.get("experiment_id"),
                     status=manifest["status"], request=request)
    return Package(root, manifest, results, trials)


__all__ = [
    "SCHEMA_VERSION", "Package", "RESULT_COLUMNS", "TRIAL_COLUMNS", "RESULT_KEY", "TRIAL_KEY",
    "write_package", "load_package", "request_fingerprint",
]
