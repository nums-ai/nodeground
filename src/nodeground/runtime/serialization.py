"""Serialize executed model summaries and observed trials into portable rows."""

import json

from nodeground.schema import METRICS
from nodeground.models.settings import candidate_parameters, method_recipe

from .model_source import model_info


def _result_identity(options, *, metadata, info):
    return {
        "method": info["method"],
        "experiment_id": options["experiment"],
        "display_name": info["display_name"],
        "family": info["family"],
        "dataset": options["dataset"],
        "label_ratio": options["label_ratio"],
        "index": options["index"],
        "seed": metadata["seed"],
        "source": info["source"],
    }


def _search_names(options, metadata, info):
    if info["source"] == "user":
        return None
    if "search_names" in metadata:
        return metadata["search_names"]
    config = options.get("config", {})
    recipe = method_recipe(
        options["method"],
        options={**config.get("common", {}), **config.get("methods", {}).get(options["method"], {})},
        search_overrides=config.get("search_spaces", {}).get(options["method"], {}),
        include_checkpoint=False,
    )
    return {dimension["name"] for dimension in recipe["search_space"]}


def _parameters_json(parameters, search_names):
    parameters = candidate_parameters(parameters, search_names=search_names)
    return None if parameters is None else json.dumps(parameters, sort_keys=True, allow_nan=False)


def flatten_summary(summary, options, *, metadata, require_selection=True):
    """Keep candidate observations separate from the selected workflow measurement."""
    info = model_info(options)
    identity = _result_identity(options, metadata=metadata, info=info)
    search_names = _search_names(options, metadata, info)
    tuned = summary.get("hp_tuned", {})
    selected = tuned.get("selected", summary.get("default", {}))
    variants = {
        variant: (summary["default"] if variant == "default" else selected)
        for variant in info["variants"]
    }
    if require_selection and info["source"] == "user" and "hp_tuned" in variants and tuned.get("selected_trial_id") is None:
        raise ValueError("hp_tuned requires a FitReport with an actual selected trial")
    rows = []
    for variant, block in variants.items():
        row = {
            **identity,
            "variant": variant,
            "status": "ok",
            "failure_reason": "",
            "selected_trial_id": (
                None if variant == "default" and not (
                    info["source"] == "user" and block == selected
                ) else tuned.get("selected_trial_id")
            ),
            "num_parameters": block.get("num_parameters"),
            "fit_seconds": block.get("fit_seconds"),
            "prediction_seconds": block.get("prediction_seconds"),
            "workflow_seconds": block.get("workflow_seconds"),
            "hyperparameters_json": _parameters_json(block.get("hparams", {}), search_names),
            "gpu_memory_applicable": metadata["device_type"] == "cuda",
            "task_type": block.get("task_type"),
            "selection_metric": block.get("selection", {}).get("metric"),
            "selection_mode": block.get("selection", {}).get("mode"),
        }
        for name, key in METRICS.items():
            for part, original in (("train", "train"), ("validation", "val"), ("test", "test")):
                row[f"{name}_{part}"] = block.get("metrics", {}).get(key, {}).get(original)
        for phase, key in (
            ("fit", "peak_gpu_memory_train"),
            ("prediction", "peak_gpu_memory_inference"),
        ):
            row[f"{phase}_gpu_memory_bytes"] = (
                block.get(key) if metadata["device_type"] == "cuda" else None
            )
        rows.append(row)
    trials = flatten_trials(
        tuned.get("trials", []), identity, selected_trial_id=tuned.get("selected_trial_id"),
        search_names=search_names,
    )
    return {"results": rows, "trials": trials}


def flatten_trials(records, identity, *, selected_trial_id=None, search_names=None):
    rows = []
    for trial in records:
        row = {
            **identity, "trial_id": trial["trial_id"],
            "selected": None if selected_trial_id is None else trial["trial_id"] == selected_trial_id,
            "task_type": trial.get("task_type"),
            "hyperparameters_json": _parameters_json(trial.get("hparams", {}), search_names),
            "selection_metric": trial.get("selection", {}).get("metric"),
            "selection_mode": trial.get("selection", {}).get("mode"),
        }
        for name, key in METRICS.items():
            for part, original in (("train", "train"), ("validation", "val"), ("test", "test")):
                row[f"{name}_{part}"] = trial.get("metrics", {}).get(key, {}).get(original)
        rows.append(row)
    return rows


def flatten_failure(options, *, metadata, status, failure_reason, measurements,
                    fit_summary=None, trial_records=None):
    """Project completed phases/candidates while leaving unsuccessful final scores empty."""
    from .timing_schema import timing_fields

    info = model_info(options)
    search_names = _search_names(options, metadata, info)
    custom = info["source"] == "user"
    settings = {
        **options["config"].get("common", {}),
        **options["config"].get("methods", {}).get(options["method"], {}),
    }
    variants = info["variants"]
    rows = []
    for variant in variants:
        row = {
            **_result_identity(options, metadata=metadata, info=info),
            "variant": variant,
            "status": status,
            "failure_reason": failure_reason,
            **timing_fields(),
            "gpu_memory_applicable": metadata["device_type"] == "cuda",
        }
        rows.append(row)
    trials = []
    preserve_default = False
    if fit_summary is not None:
        observed = flatten_summary(fit_summary, options, metadata=metadata, require_selection=False)
        tuned = fit_summary.get("hp_tuned", {})
        selected_id = tuned.get("selected_trial_id")
        selected = tuned.get("selected", {})
        for row in rows:
            if row["variant"] != "default":
                row["selected_trial_id"] = selected_id
                row.update(timing_fields(fit_seconds=selected.get("fit_seconds")))
                row["fit_gpu_memory_bytes"] = (
                    selected.get("peak_gpu_memory_train") if metadata["device_type"] == "cuda" else None
                )
                selection = selected.get("selection", {})
                row["selection_metric"] = selection.get("metric")
                row["selection_mode"] = selection.get("mode")
                row["hyperparameters_json"] = _parameters_json(
                    selected.get("hparams", settings) if custom else selected.get("hparams"),
                    search_names,
                )
        trials = observed["trials"]
        if info["family"] == "supervised" and "default" in variants:
            default_block = fit_summary.get("default", {})
            preserve_default = (
                bool(default_block.get("metrics")) and default_block.get("status", "ok") == "ok"
            )
            if preserve_default:
                default = next(r for r in observed["results"] if r["variant"] == "default")
                rows = [default, *[r for r in rows if r["variant"] != "default"]]
    elif trial_records is not None:
        identity = _result_identity(options, metadata=metadata, info=info)
        trials = flatten_trials(
            trial_records, identity, search_names=search_names,
        )
    if custom:
        fit_summary = fit_summary or {}
        selected = fit_summary.get("hp_tuned", {}).get("selected", {})
        for row in rows:
            if row["variant"] == "default" and preserve_default:
                continue
            row.update(timing_fields(
                fit_seconds=measurements.fit_resource.wall_time_sec if measurements.fit_resource else None,
                prediction_seconds=measurements.prediction_resource.wall_time_sec if measurements.prediction_resource else None,
            ))
            row["fit_gpu_memory_bytes"] = max(int(row.get("fit_gpu_memory_bytes") or 0), measurements.fit_resource.gpu_peak_allocated_bytes) if measurements.fit_resource and metadata["device_type"] == "cuda" else None
            row["prediction_gpu_memory_bytes"] = measurements.prediction_resource.gpu_peak_allocated_bytes if measurements.prediction_resource and metadata["device_type"] == "cuda" else None
            row["selected_trial_id"] = fit_summary.get("hp_tuned", {}).get("selected_trial_id")
            row["hyperparameters_json"] = json.dumps(selected.get("hparams", settings), sort_keys=True)
    return {"results": rows, "trials": trials}
