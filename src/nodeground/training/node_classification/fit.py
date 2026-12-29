"""Fit and hyperparameter-search execution helpers."""

from __future__ import annotations

from nodeground.runtime.hparam_search import observed_trial_record

from nodeground.runtime.seeding import requested_index

import math
from typing import Any

import torch
from fastprogress import progress_bar

from nodeground.runtime.timing_schema import timing_fields
from nodeground.runtime.hparam_search import TrialRecords, clone_args_with_overrides
from nodeground.runtime.resources import ResourceMetrics, add_resource_metrics
from nodeground.runtime.seeding import set_seed
from nodeground.runtime.types import count_model_parameters

from .constants import SHARED_TRAINING_HP_DEFAULTS
from .hparams import _canonicalize_hparams, _get_hp_search_budget, _get_hp_search_space, _hparam_signature, _sample_unique_hparams
from .seeding import _derive_train_seed
from nodeground.runtime.metrics import (
    _build_metric_payload,
    evaluate_node_label_predictions,
    predict_node_labels_from_logits,
    selection_metric_name_for_task,
    selection_sort_key,
)


class _TrialFailure(RuntimeError):
    """Raised when one HP trial becomes invalid and should be skipped."""




def _format_failure_reason(exc: BaseException) -> str:
    message = str(exc).strip()
    if message:
        return f"{exc.__class__.__name__}: {message}"
    return str(exc.__class__.__name__)


def _assert_finite_scalar(value: float, *, name: str) -> None:
    if not math.isfinite(float(value)):
        raise _TrialFailure(f"{name} is non-finite: {float(value)!r}")


def _assert_finite_tensor(value: torch.Tensor, *, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise _TrialFailure(f"{name} contains NaN or Inf.")


def _assert_finite_metric_payload(metric_payload: dict[str, Any]) -> None:
    for metric_name, block in dict(metric_payload.get("metrics", {}) or {}).items():
        for split_name, value in dict(block or {}).items():
            _assert_finite_scalar(
                float(value),
                name=f"{metric_name}.{split_name}",
            )




def _build_search_trial_record(
    *,
    trial_id: int,
    metric_payload: dict[str, Any],
    hparams: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    normalized_hparams = _canonicalize_hparams(hparams or {})
    record = observed_trial_record(trial_id, metric_payload, normalized_hparams, seed=seed)
    if not normalized_hparams:
        record.pop("hparams")
    return record


def _build_skipped_trial_record(
    *,
    trial_id: int,
    hparams: dict[str, Any] | None,
    seed: int | None = None,
    failure_reason: str,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "trial_id": int(trial_id),
        "status": "skipped",
        "seed": seed,
        "failure_reason": str(failure_reason).strip()[:1000],
    }
    normalized_hparams = _canonicalize_hparams(hparams or {})
    if normalized_hparams:
        record["hparams"] = normalized_hparams
    return record


def _default_hparams(args) -> dict[str, Any]:
    defaults = {}
    for dim in _get_hp_search_space(args):
        name = str(getattr(dim, "name", "")).strip()
        if not name or not hasattr(args, name):
            continue
        defaults[name] = getattr(args, name)
    return _canonicalize_hparams(defaults)


def _build_trial_summary(
    *,
    result: dict[str, Any],
    metric_payload: dict[str, Any],
) -> dict[str, Any]:
    train_resource = add_resource_metrics(
        ResourceMetrics.from_dict(result.get("train_resource")),
        ResourceMetrics.from_dict(result.get("validation_resource")),
    )
    inference_resource = ResourceMetrics.from_dict(result.get("inference_resource"))
    summary = {
        **timing_fields(
            fit_seconds=train_resource.wall_time_sec,
            prediction_seconds=inference_resource.wall_time_sec,
        ),
        "peak_gpu_memory_train": int(train_resource.gpu_peak_allocated_bytes),
        "peak_gpu_memory_inference": int(inference_resource.gpu_peak_allocated_bytes),
        "num_parameters": int(result.get("num_parameters", 0) or 0),
    }
    summary.update(_build_metric_payload(metric_payload))
    return summary


def _fit_once(
    method,
    *,
    graph,
    predictor_input: torch.Tensor,
    args,
    task_type: str,
    show_progress: bool,
) -> dict[str, Any]:
    labels = graph.y
    predictor = method.build_predictor(
        args=args,
        in_dim=method.predictor_input_feature_dim(predictor_input),
        out_dim=method._context.num_classes,
    )
    predictor = method._prepare_predictor(
        predictor,
        graph,
        predictor_input,
    )
    optimizer = method.build_optimizer(predictor, args)
    patience = getattr(
        args, "predictor_patience", SHARED_TRAINING_HP_DEFAULTS["predictor_patience"]
    )
    if patience is None:
        patience = SHARED_TRAINING_HP_DEFAULTS["predictor_patience"]
    patience = int(patience)
    max_epochs = getattr(
        args, "predictor_max_epochs", SHARED_TRAINING_HP_DEFAULTS["predictor_max_epochs"]
    )
    if max_epochs is None:
        max_epochs = SHARED_TRAINING_HP_DEFAULTS["predictor_max_epochs"]
    max_epochs = int(max_epochs)

    val_mask = getattr(graph, "val_mask", None)


    best_state_dict: dict[str, torch.Tensor] | None = None
    best_key = (float("-inf"), float("-inf"))
    no_improve = 0
    train_resource = ResourceMetrics()
    validation_resource = ResourceMetrics()
    device = predictor_input.device
    epoch_iter = range(1, max_epochs + 1)
    if show_progress:
        epoch_iter = progress_bar(epoch_iter, leave=True)
        epoch_iter.comment = method.method_name

    for _epoch in epoch_iter:

        def _train_step():
            predictor.train()
            optimizer.zero_grad(set_to_none=True)
            logits, aux_loss = method._extract_logits_and_aux_loss(
                method._forward_predictor(predictor, graph, predictor_input)
            )
            loss = method.compute_loss(
                logits=logits,
                aux_loss=aux_loss,
                graph=graph,
                predictor_input=predictor_input,
                predictor=predictor,
                args=args,
                task_type=task_type,
            )
            _assert_finite_tensor(loss, name="train loss")
            loss.backward()
            optimizer.step()
            return loss

        loss, train_metrics = method._measure(_train_step, device=device)
        train_resource = add_resource_metrics(train_resource, train_metrics)
        _assert_finite_scalar(float(loss.item()), name="train loss")

        def _val_eval_step():
            predictor.eval()
            with torch.no_grad():
                logits, _ = method._extract_logits_and_aux_loss(
                    method._forward_predictor(predictor, graph, predictor_input)
                )
                _assert_finite_tensor(logits, name="validation logits")
                predictions = predict_node_labels_from_logits(logits)
                metric_payload = evaluate_node_label_predictions(
                    predictions,
                    labels,
                    train_mask=None,
                    val_mask=val_mask,
                    test_mask=None,
                    task_type=task_type,
                    logits=logits,
                )
            val_block = dict(
                dict(metric_payload.get("metrics", {}) or {}).get(
                    selection_metric_name_for_task(task_type), {}
                )
                or {}
            )
            return float(val_block.get("val", 0.0))

        val_score, eval_metrics = method._measure(_val_eval_step, device=device)
        validation_resource = add_resource_metrics(validation_resource, eval_metrics)
        _assert_finite_scalar(float(val_score), name=method.selection_metric_name(task_type))

        current_key = selection_sort_key(
            {
                "task_type": task_type,
                "selection": {"metric": selection_metric_name_for_task(task_type), "mode": "min"},
                "metrics": {
                    selection_metric_name_for_task(task_type): {
                        "train": float(loss.item()),
                        "val": float(val_score),
                        "test": 0.0,
                    }
                },
            },
            split="val",
            tie_break_split="train",
        )
        if current_key > best_key:
            best_key = current_key
            best_state_dict = {
                name: tensor.detach().cpu().clone()
                for name, tensor in predictor.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1

        if show_progress:
            epoch_iter.comment = (
                f"{method.method_name} | loss={float(loss.item()):.4f} | "
                f"best_{method.selection_metric_name(task_type)}={-best_key[0]:.4f}"
            )
        if patience and no_improve >= patience:
            break

    if best_state_dict is None:
        raise RuntimeError(
            f"{method.method_name} training did not produce a valid best checkpoint."
        )

    predictor.load_state_dict(best_state_dict)

    def _final_eval_step():
        predictor.eval()
        with torch.no_grad():
            logits, _ = method._extract_logits_and_aux_loss(
                method._forward_predictor(predictor, graph, predictor_input)
            )
            _assert_finite_tensor(logits, name="final logits")
            predictions = predict_node_labels_from_logits(logits)
            metric_payload = method._context._evaluate_candidate(predictions, logits=logits, task_type=task_type)
        return predictions, logits.detach().cpu().clone(), metric_payload

    (best_predictions, best_metric_logits, best_metric_payload), final_eval_metrics = (
        method._measure(
            _final_eval_step,
            device=device,
        )
    )
    _assert_finite_metric_payload(best_metric_payload)

    num_parameters = count_model_parameters(predictor)
    predictor = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "predictions": best_predictions.detach().cpu().clone(),
        "metric_logits": best_metric_logits,
        "metrics": method._context._model_metric_view(_build_metric_payload(best_metric_payload)),
        "best_state_dict": best_state_dict,
        "num_parameters": int(num_parameters),
        "train_resource": train_resource.to_dict(),
        "validation_resource": validation_resource.to_dict(),
        "inference_resource": final_eval_metrics.to_dict(),
    }


def _fit_with_search(
    method,
    *,
    graph,
    predictor_input: torch.Tensor,
    task_type: str,
    args,
    hp_search_seed: int,
) -> dict[str, Any]:
    run_search = bool(_get_hp_search_space(args)) and _get_hp_search_budget(args) > 1
    with method._context._candidate_scope(1):
        default_result = method._fit_once(
            graph=graph,
            predictor_input=predictor_input,
            args=args,
            task_type=task_type,
            show_progress=not run_search,
        )
        default_metric_payload = method._context._model_metric_view(dict(default_result.get("metrics") or {}))
        if not default_metric_payload:
            default_metric_payload = method._context._evaluate_candidate(
                default_result["predictions"], logits=default_result.get("metric_logits"), task_type=task_type,
            )
    default_summary = method._context._model_metric_view(method._build_trial_summary(
        result=default_result,
        metric_payload=default_metric_payload,
    ))
    default_hparams = method._default_hparams(args)
    default_summary["hparams"] = dict(default_hparams)
    best_result = default_result
    best_metric_payload = default_metric_payload
    selected_summary = dict(default_summary)
    selected_args = args
    selected_trial_id = 1
    total_train_resource = add_resource_metrics(
        ResourceMetrics.from_dict(default_result.get("train_resource")),
        ResourceMetrics.from_dict(default_result.get("validation_resource")),
    )
    total_eval_resource = ResourceMetrics.from_dict(default_result.get("inference_resource"))
    trial_records = TrialRecords(args, persist=method._context._candidate_trial_recorder)
    successful_trials = 0
    skipped_trials = 0

    trial_records.append(
        method._context._model_metric_view(_build_search_trial_record(
            trial_id=1,
            metric_payload=default_metric_payload,
            hparams=default_hparams,
            seed=_derive_train_seed(args, str(args.dataset), requested_index(args)),
        ))
    )
    successful_trials += 1

    if run_search:
        search_budget = _get_hp_search_budget(args)
        seen_signatures = {_hparam_signature(default_hparams)}
        split_index = requested_index(args)
        sampled_trials = _sample_unique_hparams(
            args=args,
            dataset_name=str(getattr(args, "dataset", "")),
            split_index=split_index,
            split_seed=hp_search_seed,
            search_space=_get_hp_search_space(args),
            max_trials=search_budget - 1,
            seen_signatures=seen_signatures,
        )
        print(
            f"[HP Search] {method.method_name}: running {len(sampled_trials)} random trials "
            f"with seed {hp_search_seed} and selecting by {method.selection_metric_name(task_type)}."
        )
        for trial_id, sampled in enumerate(sampled_trials, start=2):
            trial_args = clone_args_with_overrides(args, sampled["params"])
            set_seed(int(sampled["seed"]))
            try:
                with method._context._candidate_scope(int(trial_id)):
                    result = method._fit_once(
                        graph=graph,
                        predictor_input=predictor_input,
                        args=trial_args,
                        task_type=task_type,
                        show_progress=False,
                    )
                    metric_payload = method._context._model_metric_view(dict(result.get("metrics") or {}))
                    if not metric_payload:
                        metric_payload = method._context._evaluate_candidate(result["predictions"], logits=result.get("metric_logits"), task_type=task_type)
                _assert_finite_metric_payload(metric_payload)
                summary = method._context._model_metric_view(method._build_trial_summary(
                    result=result,
                    metric_payload=metric_payload,
                ))
                trial_hparams = method._default_hparams(trial_args)
                summary["hparams"] = dict(trial_hparams)
                record = method._context._model_metric_view(_build_search_trial_record(
                    trial_id=int(trial_id),
                    metric_payload=metric_payload,
                    hparams=trial_hparams,
                    seed=int(sampled["seed"]),
                ))
                train_resource = add_resource_metrics(
                    ResourceMetrics.from_dict(result.get("train_resource")),
                    ResourceMetrics.from_dict(result.get("validation_resource")),
                )
                eval_resource = ResourceMetrics.from_dict(result.get("inference_resource"))
                select_trial = method.selection_key(metric_payload) > method.selection_key(best_metric_payload)
            except (KeyboardInterrupt, SystemExit, ImportError, OSError):
                raise
            except Exception as exc:  # noqa: BLE001
                skipped_trials += 1
                reason = _format_failure_reason(exc)
                trial_records.append(
                    _build_skipped_trial_record(
                        trial_id=int(trial_id),
                        hparams=sampled["params"],
                        seed=int(sampled["seed"]),
                        failure_reason=reason,
                    )
                )
                print(
                    f"[HP Search] {method.method_name}: skipped trial {int(trial_id)} "
                    f"due to {reason}"
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                # Persist one outcome only after candidate scoring and selection succeed.
                trial_records.append(record)
                successful_trials += 1
                total_train_resource = add_resource_metrics(total_train_resource, train_resource)
                total_eval_resource = add_resource_metrics(total_eval_resource, eval_resource)
                if select_trial:
                    best_result = result
                    best_metric_payload = metric_payload
                    selected_summary = dict(summary)
                    selected_args = trial_args
                    selected_trial_id = int(trial_id)
            best_val_block = dict(
                dict(best_metric_payload.get("metrics", {}) or {}).get(
                    selection_metric_name_for_task(task_type), {}
                )
                or {}
            )
            completed_trials = len(trial_records)
            if completed_trials % 50 == 0 or trial_id == len(sampled_trials) + 1:
                print(
                    f"[HP Search] {method.method_name}: "
                    f"{completed_trials:>3}/{search_budget} trials complete "
                    f"| best_val={float(best_val_block.get('val', 0.0)):.4f} "
                    f"| skipped={skipped_trials}"
                )

    return {
        "selected_predictor_args": selected_args,
        "selected_predictor_state_dict": dict(best_result.get("best_state_dict", {}) or {}),
        "selected_predictor_input": best_result.get("predictor_input", predictor_input),
        "default_summary": default_summary,
        "selected_summary": selected_summary,
        "search_summary": {
            "fit_stage_gpu_peak_allocated_bytes": max(
                int(total_train_resource.gpu_peak_allocated_bytes),
                int(total_eval_resource.gpu_peak_allocated_bytes),
            ),
            "completed_trials": len(trial_records),
            "successful_trials": int(successful_trials),
            "skipped_trials": int(skipped_trials),
        },
        "trial_records": trial_records,
        "selected_trial_id": int(selected_trial_id),
    }


__all__ = [
    "_build_trial_summary",
    "_default_hparams",
    "_fit_once",
    "_fit_with_search",
]
