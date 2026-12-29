"""Shared predictor adaptation for frozen foundation-model encoders."""

from __future__ import annotations


from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from nodeground.runtime.types import count_model_parameters
from nodeground.runtime.timing_schema import timing_fields
from nodeground.runtime.resources import ResourceMetrics, measure_execution
from nodeground.runtime.metrics import (
    _build_metric_payload,
    compute_supervised_loss,
    evaluate_node_label_predictions,
    predict_node_labels_from_logits,
    selection_sort_key,
)


@dataclass(frozen=True)
class PredictorAdaptationResult:
    state_dict: dict[str, Tensor]
    num_parameters: int
    metric_payload: dict[str, Any]


def validate_graph(
    graph: Data,
    labels: Tensor,
    *,
    method_name: str,
    num_classes: int,
) -> tuple[int, int]:
    if getattr(graph, "x", None) is None:
        raise RuntimeError(f"{method_name} requires graph.x node features.")
    if getattr(graph, "edge_index", None) is None:
        raise RuntimeError(f"{method_name} requires graph.edge_index.")
    valid = labels[labels >= 0]
    if valid.numel() == 0:
        raise RuntimeError(f"{method_name} requires at least one valid label.")
    num_classes = int(num_classes)
    if num_classes < 2:
        raise RuntimeError(f"{method_name} requires at least two classes.")
    num_nodes = int(getattr(graph, "num_nodes", labels.numel()) or labels.numel())
    return num_nodes, num_classes


def has_labeled_train_context(train_mask: Tensor | None, labels: Tensor) -> bool:
    labels = labels.detach().cpu().view(-1).to(torch.long)
    if train_mask is None:
        return bool((labels >= 0).any())
    mask = train_mask.detach().cpu()
    if mask.dtype == torch.bool:
        return bool((mask & (labels >= 0)).any())
    indices = mask.to(torch.long)
    indices = indices[(indices >= 0) & (indices < labels.numel())]
    return bool((labels.index_select(0, indices) >= 0).any()) if indices.numel() else False


def _clone_state_dict_cpu(module: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _train_predictor(
    *,
    predictor: nn.Module,
    features: Tensor,
    graph: Data,
    task_type: str,
    args: Any,
    default_lr: float,
    method_name: str,
) -> dict[str, Tensor]:
    labels = graph.y.view(-1).to(torch.long)
    optimizer = torch.optim.Adam(
        predictor.parameters(),
        lr=float(getattr(args, "predictor_lr", default_lr)),
        weight_decay=float(getattr(args, "predictor_weight_decay", 0.0)),
    )
    patience = int(getattr(args, "predictor_patience", 200))
    max_epochs = int(getattr(args, "predictor_max_epochs", 2500))
    train_mask = getattr(graph, "train_mask", None)
    val_mask = getattr(graph, "val_mask", None)
    best_state: dict[str, Tensor] | None = None
    best_key = (float("-inf"), float("-inf"))
    no_improve = 0
    for _epoch in range(1, max_epochs + 1):
        predictor.train()
        optimizer.zero_grad(set_to_none=True)
        logits = predictor(features)
        loss = compute_supervised_loss(
            logits,
            labels,
            task_type=task_type,
            mask=train_mask,
        )
        if not bool(torch.isfinite(loss).all()):
            raise RuntimeError(f"{method_name} predictor loss became non-finite.")
        loss.backward()
        optimizer.step()

        predictor.eval()
        with torch.no_grad():
            val_logits = predictor(features)
            val_predictions = predict_node_labels_from_logits(val_logits)
            val_metrics = evaluate_node_label_predictions(
                val_predictions,
                labels,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=None,
                task_type=task_type,
                logits=val_logits,
            )
        key = selection_sort_key(
            val_metrics,
            split="val",
            tie_break_split="train",
        )
        if key > best_key:
            best_key = key
            best_state = _clone_state_dict_cpu(predictor)
            no_improve = 0
        else:
            no_improve += 1
        if patience > 0 and no_improve >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"{method_name} predictor training did not produce a valid checkpoint.")
    predictor.load_state_dict(best_state)
    return best_state


def _evaluate_predictor(
    *,
    predictor: nn.Module,
    features: Tensor,
    task_type: str,
    evaluate,
) -> dict[str, Any]:
    predictor.eval()
    with torch.no_grad():
        logits = predictor(features)
        predictions = predict_node_labels_from_logits(logits)
        metrics = evaluate(predictions, task_type=task_type, logits=logits)
    return metrics


def adapt_predictor(
    *,
    predictor: nn.Module,
    features: Tensor,
    graph: Data,
    task_type: str,
    args: Any,
    device: Any,
    default_lr: float,
    method_name: str,
    evaluate,
) -> tuple[PredictorAdaptationResult, ResourceMetrics, ResourceMetrics]:
    state_dict, train_resource = measure_execution(
        lambda: _train_predictor(
            predictor=predictor,
            features=features,
            graph=graph,
            task_type=task_type,
            args=args,
            default_lr=default_lr,
            method_name=method_name,
        ),
        device=device,
    )
    metrics, inference_resource = measure_execution(
        lambda: _evaluate_predictor(
            predictor=predictor,
            features=features,
            task_type=task_type,
            evaluate=evaluate,
        ),
        device=device,
    )
    return (
        PredictorAdaptationResult(
            state_dict=state_dict,
            num_parameters=count_model_parameters(predictor),
            metric_payload=metrics,
        ),
        train_resource,
        inference_resource,
    )


def build_trial_summary(
    *,
    metric_payload: Mapping[str, Any],
    train_resource: ResourceMetrics,
    inference_resource: ResourceMetrics,
    num_parameters: int,
    hparams: Mapping[str, Any],
) -> dict[str, Any]:
    summary = {
        **timing_fields(
            fit_seconds=train_resource.wall_time_sec,
            prediction_seconds=inference_resource.wall_time_sec,
        ),
        "peak_gpu_memory_train": int(train_resource.gpu_peak_allocated_bytes),
        "peak_gpu_memory_inference": int(inference_resource.gpu_peak_allocated_bytes),
        "num_parameters": int(num_parameters),
        "hparams": dict(hparams),
    }
    summary.update(_build_metric_payload(dict(metric_payload)))
    return summary
