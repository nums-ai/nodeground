"""Single-run evaluation runner."""

from __future__ import annotations

import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

from nodeground.models.registry import build_method_from_args, get_method_spec
from nodeground.paths import ARTIFACTS_ROOT
from nodeground.protocol import format_ratio_tag
from nodeground.data.spec import build_dataset_spec_from_args
from nodeground.runtime.metrics import (
    _build_metric_payload,
    _format_metric_summary,
    _metric_block,
    _selection_value,
    selection_metric_name_for_task,
)

from .resources import ResourceMetrics, measure_execution
from .seeding import set_seed
from .timing_schema import finalize_fit_summary, finalize_runtime_result, timing_fields
from nodeground.models import FitReport, ModelContext, Predictions

from .model_data import CandidateObservations, prepare_model_input
from .types import RunMeasurements


def _int_or_zero(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _merge_selected_predict_summary(
    summary: dict,
    *,
    metric_payload: dict,
    fit_resource: dict | None,
    predict_resource: dict | None,
    predict_num_parameters: int | None = None,
) -> dict:
    fit_metric = ResourceMetrics.from_dict(fit_resource)
    resource = ResourceMetrics.from_dict(predict_resource)
    merged = dict(summary or {})
    default_block = dict(merged.get("default", {}) or {})
    hp_tuned_block = dict(merged.get("hp_tuned", {}) or {})
    selected_block = dict(hp_tuned_block.get("selected", {}) or {})
    search_block = dict(hp_tuned_block.get("search", {}) or {})
    existing_train_peak = _int_or_zero(selected_block.get("peak_gpu_memory_train"))
    search_fit_peak = _int_or_zero(search_block.get("fit_stage_gpu_peak_allocated_bytes"))

    selected_block.update(_build_metric_payload(metric_payload))
    selected_block.update(
        timing_fields(
            fit_seconds=fit_metric.wall_time_sec, prediction_seconds=resource.wall_time_sec
        )
    )
    selected_block["peak_gpu_memory_train"] = max(
        existing_train_peak,
        search_fit_peak,
        int(fit_metric.gpu_peak_allocated_bytes),
    )
    selected_block["peak_gpu_memory_inference"] = int(resource.gpu_peak_allocated_bytes)
    if predict_num_parameters is not None:
        selected_block["num_parameters"] = int(predict_num_parameters)
    hp_tuned_block["selected"] = selected_block
    hp_tuned_block["search"] = search_block
    if not dict(default_block.get("metrics", {}) or {}):
        default_block = dict(selected_block)

    merged["default"] = default_block
    merged["hp_tuned"] = hp_tuned_block
    return finalize_runtime_result(
        merged,
        fit_seconds=float(fit_metric.wall_time_sec),
        prediction_seconds=float(resource.wall_time_sec),
        fit_peak_memory=int(selected_block["peak_gpu_memory_train"]),
        prediction_peak_memory=int(selected_block["peak_gpu_memory_inference"]),
    )


def _normalize_predict_result(result, *, data):
    import torch

    if not isinstance(result, Predictions):
        raise TypeError("predict must return Predictions(logits=...)")
    logits = torch.as_tensor(result.logits)
    expected = (int(data.graph.num_nodes), data.num_classes)
    if tuple(logits.shape) != expected or not bool(torch.isfinite(logits).all()):
        raise ValueError(f"predict must return finite logits with shape {expected}")
    predictions = logits.argmax(dim=1) if result.predictions is None else torch.as_tensor(result.predictions)
    if tuple(predictions.shape) != (expected[0],) or not bool(torch.isfinite(predictions).all()):
        raise ValueError(f"predictions must have shape {(expected[0],)} and be finite")
    if bool(((predictions < 0) | (predictions >= expected[1]) | (predictions != predictions.long())).any()):
        raise ValueError("predictions must contain valid integer class IDs")
    metadata = dict(result.metadata or {})
    metadata["logits"] = logits
    return predictions, result.num_parameters, metadata


def _fit_summary(report, *, config, require_selected=False, validate_trials=True, default_candidate=None,
                 candidate_trials=()):
    if report is None:
        report = FitReport()
    if not isinstance(report, FitReport):
        raise TypeError("fit must return None or FitReport")
    if not validate_trials:
        return report
    trial_ids = [trial.get("trial_id") for trial in report.trials]
    if any(type(trial_id) is not int or trial_id <= 0 for trial_id in trial_ids):
        raise ValueError("FitReport trials require positive integer trial IDs")
    if len(set(trial_ids)) != len(trial_ids):
        raise ValueError("FitReport trial IDs must be distinct")
    observed = {trial["trial_id"]: trial for trial in candidate_trials}
    trials = [deepcopy(observed.get(trial["trial_id"], trial)) for trial in report.trials]
    selected_id = report.selected_trial_id
    selected_trial = next((trial for trial in trials if trial["trial_id"] == selected_id), None)
    if selected_id is not None and (
        type(selected_id) is not int or selected_trial is None or selected_trial.get("status") != "ok"
    ):
        raise ValueError("FitReport selected_trial_id must identify a successful observed trial")
    if require_selected and selected_trial is None:
        raise ValueError("A tuned model requires a selected trial in FitReport")
    summary = {
        "diagnostics": deepcopy(report.summary),
        "hp_tuned": {
            "trials": trials,
            "selected_trial_id": selected_id,
            "selected": {"hparams": selected_trial.get("hparams", config) if selected_trial else config},
            "search": {},
        },
    }
    if default_candidate is not None:
        summary["default"] = deepcopy(default_candidate)
    return FitReport(trials=trials, selected_trial_id=selected_id, summary=summary)


def _resource_payload_with_predict_metadata(
    resource: ResourceMetrics, predict_metadata: dict
) -> dict:
    payload = resource.to_dict()
    for key in ("inference_gpu_peak_allocated_bytes", "gpu_peak_allocated_bytes"):
        if key not in predict_metadata:
            continue
        try:
            external_peak = int(predict_metadata.get(key) or 0)
        except (TypeError, ValueError):
            continue
        payload["gpu_peak_allocated_bytes"] = max(
            int(payload.get("gpu_peak_allocated_bytes", 0) or 0),
            int(external_peak),
        )
        break
    return payload


def _default_results_dir(args, identity) -> Path:
    base_dir = (
        ARTIFACTS_ROOT
        / "results"
        / str(identity["family"])
        / str(identity["method"])
        / str(args.dataset)
        / format_ratio_tag(args.train_ratio, args.val_ratio, args.test_ratio)
    )
    return base_dir / f"idx{int(args.index):03d}"


def _save_single_run_results_json(summary: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(dict(summary), fh, indent=2, sort_keys=False)
        fh.write("\n")



def run_node_classification_benchmark(
    args, *, method=None, model_factory=None, model_config=None, identity=None, model_spec=None,
    measurements: RunMeasurements | None = None,
) -> Path:
    dataset_spec = build_dataset_spec_from_args(args)
    set_seed(int(args.seed))
    is_custom = bool(getattr(args, "model_entrypoint", None))
    if is_custom:
        if method is None and model_factory is None:
            raise ValueError("A custom entrypoint requires a supplied model factory")
        spec = model_spec
    else:
        spec = model_spec if model_spec is not None else get_method_spec(str(getattr(args, "method", "")))
        if method is None:
            method = build_method_from_args(args)
    if measurements is None:
        measurements = RunMeasurements()
    identity = identity or {
        "method": method.method_name, "family": method.method_family,
    }
    run_root = (
        Path(args.results_dir)
        if getattr(args, "results_dir", None)
        else _default_results_dir(args, identity)
    )
    run_root.mkdir(parents=True, exist_ok=True)
    if not is_custom and not method.supports_family(dataset_spec.family):
        raise ValueError(
            f"Method {method.method_name!r} is a {method.method_family!r} method and does not "
            f"support dataset family {dataset_spec.family!r}. Supported dataset families: "
            f"{', '.join(str(name) for name in method.supported_families)}."
        )
    if spec is not None and not spec.supports_dataset_name(dataset_spec.name):
        supported = ", ".join(str(name) for name in (spec.supported_datasets or ()))
        raise ValueError(
            f"Method {method.method_name!r} does not support dataset {dataset_spec.name!r}. "
            f"Supported datasets: {supported}."
        )

    print("=" * 60)
    print("NODE CLASSIFICATION RUN")
    print("=" * 60)
    print(f"[Run] Method: {identity['method']}")
    print(f"[Run] Method family: {identity['family']}")
    print(f"[Run] Dataset: {dataset_spec.name} ({dataset_spec.family})")
    print(f"[Run] Input structure: {getattr(method, 'input_structure', 'graph')}")
    split_setting_text = (
        f"[Run] Split setting: "
        f"ratio={float(args.train_ratio):.2f}/{float(args.val_ratio):.2f}/{float(args.test_ratio):.2f}"
    )
    split_setting_text += f", index={int(args.index)}"
    print(split_setting_text)
    print(f"[Run] Global seed: {int(args.seed)}")
    print(f"[Run] Results root: {run_root}")

    prepared = prepare_model_input(args, dataset_spec)
    data = prepared.data
    default_candidate = None
    candidate_observations = None
    if is_custom:
        from nodeground.training.node_classification.fit import _assert_finite_metric_payload

        candidate_observations = CandidateObservations(args, prepared.evaluate, _assert_finite_metric_payload)

    def record_default_candidate(summary):
        nonlocal default_candidate
        default_candidate = candidate_observations.default_summary(summary)

    context = ModelContext(
        args, run_root, args.device, dataset_spec, data,
        candidate_observations.evaluate if is_custom else prepared.evaluate,
        _default_candidate_recorder=record_default_candidate if is_custom else None,
        _candidate_scope_factory=candidate_observations.scope if is_custom else None,
        _candidate_trial_recorder=candidate_observations.record_trial if is_custom else None,
    )

    def fit():
        nonlocal method
        # Prepare common data before a shared trainer switches to its training seed.
        data.graph
        if model_factory is not None:
            method = model_factory()
        measurements.usercode_started = True
        report = method.fit(data, context)
        data.graph
        return _fit_summary(
            report, config=model_config if model_config is not None else getattr(method, "config", {}),
            require_selected=is_custom and "hp_tuned" in identity.get("variants", ()),
            validate_trials=is_custom,
            default_candidate=default_candidate,
            candidate_trials=candidate_observations.trials if is_custom else (),
        )

    report, fit_resource = measure_execution(fit, device=args.device)
    measurements.fit_resource = fit_resource
    _save_single_run_results_json(
        finalize_fit_summary(
            report.summary, fit_seconds=fit_resource.wall_time_sec,
            fit_peak_memory=fit_resource.gpu_peak_allocated_bytes,
        ), run_root / "fit-summary.json",
    )
    import torch

    with torch.no_grad() if is_custom else nullcontext():
        predict_result, predict_resource = measure_execution(
            lambda: method.predict(data, context), device=args.device,
        )
    measurements.prediction_resource = predict_resource
    predictions, predict_num_parameters, predict_metadata = _normalize_predict_result(
        predict_result, data=data,
    )
    task_type = data.task_type
    metric_payload = prepared.evaluate(
        predictions, logits=predict_metadata["logits"], task_type=task_type,
    )
    selection_metric = selection_metric_name_for_task(task_type)
    print(
        f"[Run] Selected prediction task={task_type} | "
        f"acc: {_format_metric_summary(_metric_block(metric_payload, metric_name='acc'))} | "
        f"{selection_metric}: "
        f"train={_selection_value(metric_payload, split='train'):.4f} | "
        f"val={_selection_value(metric_payload, split='val'):.4f} | "
        f"test={_selection_value(metric_payload, split='test'):.4f}"
    )
    summary = _merge_selected_predict_summary(
        report.summary,
        metric_payload=metric_payload,
        fit_resource=fit_resource.to_dict(),
        predict_resource=_resource_payload_with_predict_metadata(
            predict_resource, predict_metadata
        ),
        predict_num_parameters=predict_num_parameters,
    )

    if not is_custom:
        finalize = getattr(method, "finalize_summary", None)
        if callable(finalize):
            summary = finalize(summary, metric_payload=metric_payload, context=context)

    _save_single_run_results_json(summary, run_root / "results.json")
    print(f"[Run] Saved benchmark results to {run_root / 'results.json'}")
    return run_root


__all__ = ["run_node_classification_benchmark"]
