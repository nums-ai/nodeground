"""Prediction, loss, and metric helpers for node-classification tasks."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, roc_auc_score

TASK_TYPE_BINARY = "binary"
TASK_TYPE_MULTICLASS = "multiclass"

_TASK_TO_METRICS = {
    TASK_TYPE_BINARY: ("rocauc", "acc", "bce_loss", "precision"),
    TASK_TYPE_MULTICLASS: ("macro_f1", "acc", "ce_loss"),
}
_TASK_TO_SELECTION_METRIC = {
    TASK_TYPE_BINARY: "bce_loss",
    TASK_TYPE_MULTICLASS: "ce_loss",
}
_TASK_TO_SELECTION_MODE = {
    TASK_TYPE_BINARY: "min",
    TASK_TYPE_MULTICLASS: "min",
}


def infer_task_type(labels: torch.Tensor) -> str:
    y = labels.view(-1).to(torch.long)
    valid = y[y >= 0]
    num_classes = int(torch.unique(valid).numel()) if valid.numel() > 0 else 0
    if num_classes == 2:
        return TASK_TYPE_BINARY
    return TASK_TYPE_MULTICLASS


def selection_metric_name_for_task(task_type: str) -> str:
    task = str(task_type).strip().lower()
    return str(_TASK_TO_SELECTION_METRIC.get(task, "ce_loss"))


def selection_mode_for_task(task_type: str) -> str:
    task = str(task_type).strip().lower()
    return str(_TASK_TO_SELECTION_MODE.get(task, "min"))


def _selection_direction_sign(task_type: str) -> float:
    return -1.0 if selection_mode_for_task(task_type) == "min" else 1.0


def _resolve_index(
    mask_local: torch.Tensor | None,
    *,
    target_device: torch.device,
    labels: torch.Tensor,
    use_all_when_none: bool,
) -> torch.Tensor | None:
    labels_local = labels if labels.device == target_device else labels.to(target_device)
    valid_mask = labels_local >= 0
    if mask_local is None:
        if not use_all_when_none:
            return None
        if bool(valid_mask.any()):
            return valid_mask
        return None

    if mask_local.device != target_device:
        mask_local = mask_local.to(target_device)
    if mask_local.dtype == torch.bool:
        candidate = mask_local & valid_mask
        if not bool(candidate.any()):
            return None
        return candidate
    if mask_local.numel() == 0:
        return None
    indices = mask_local.to(torch.long)
    indices = indices[(indices >= 0) & (indices < int(labels_local.numel()))]
    if indices.numel() == 0:
        return None
    valid_indices = indices[valid_mask[indices]]
    if valid_indices.numel() == 0:
        return None
    return valid_indices


def _binary_logit_diff(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 1:
        return logits.to(torch.float32)
    if logits.size(-1) == 1:
        return logits.squeeze(-1).to(torch.float32)
    if logits.size(-1) < 2:
        raise RuntimeError("Binary evaluation requires at least two logits or a single-logit output.")
    return (logits[:, 1] - logits[:, 0]).to(torch.float32)


@torch.no_grad()
def predict_node_labels_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 1:
        return (logits > 0).to(torch.long)
    if logits.size(-1) == 1:
        return (logits.squeeze(-1) > 0).to(torch.long)
    return logits.argmax(dim=1)


def compute_supervised_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    task_type: str,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    task = str(task_type).strip().lower()
    index = _resolve_index(
        mask,
        target_device=logits.device,
        labels=labels,
        use_all_when_none=True,
    )
    if index is None:
        return logits.sum() * 0.0

    labels_local = labels if labels.device == logits.device else labels.to(logits.device)
    if task == TASK_TYPE_BINARY:
        binary_targets = (labels_local > 0).to(torch.float32)
        score = _binary_logit_diff(logits)
        return F.binary_cross_entropy_with_logits(score[index], binary_targets[index])
    return F.cross_entropy(logits[index], labels_local[index].to(torch.long))


def _empty_metric_block() -> dict[str, float]:
    return {
        "train": 0.0,
        "val": 0.0,
        "test": 0.0,
    }


def _metric_display_name(task_type: str) -> str:
    metric_name = selection_metric_name_for_task(task_type)
    return f"{metric_name} (lower is better)"


def _metric_block(summary: dict[str, Any], metric_name: str = "acc") -> dict[str, float]:
    metrics_map = summary.get("metrics")
    block = metrics_map.get(metric_name) if isinstance(metrics_map, dict) else None
    if not isinstance(block, dict):
        return _empty_metric_block()
    return {
        "train": float(block.get("train", 0.0)),
        "val": float(block.get("val", 0.0)),
        "test": float(block.get("test", 0.0)),
    }


def _build_metric_payload(metric_payload: dict[str, Any]) -> dict[str, Any]:
    task_type = str(metric_payload.get("task_type", TASK_TYPE_MULTICLASS)).strip().lower()
    selection = dict(metric_payload.get("selection", {}) or {})
    metric_names = _TASK_TO_METRICS.get(task_type, _TASK_TO_METRICS[TASK_TYPE_MULTICLASS])
    metrics = dict(metric_payload.get("metrics", {}) or {})
    partitions = ("train", "val", "test")
    if metrics:
        partitions = tuple(
            split for split in partitions if any(split in dict(block or {}) for block in metrics.values())
        )
    normalized_metrics = {
        str(name): {
            split: float(dict(metrics.get(name, {}) or {}).get(split, 0.0))
            for split in partitions
        }
        for name in metric_names
    }
    return {
        "task_type": task_type,
        "selection": {
            "metric": str(selection.get("metric", selection_metric_name_for_task(task_type))),
            "mode": str(selection.get("mode", selection_mode_for_task(task_type))),
        },
        "metrics": normalized_metrics,
    }


def _format_metric_summary(metrics: dict[str, float]) -> str:
    return (
        f"train={100.0 * float(metrics.get('train', 0.0)):.2f}% | "
        f"val={100.0 * float(metrics.get('val', 0.0)):.2f}% | "
        f"test={100.0 * float(metrics.get('test', 0.0)):.2f}%"
    )


def _selection_value(metric_payload: dict[str, Any], *, split: str) -> float:
    selection = dict(metric_payload.get("selection", {}) or {})
    metric_name = str(selection.get("metric", "")).strip().lower()
    metric_block = dict(dict(metric_payload.get("metrics", {}) or {}).get(metric_name, {}) or {})
    return float(metric_block.get(split, 0.0))


def selection_sort_key(metric_payload: dict[str, Any], *, split: str, tie_break_split: str = "train") -> tuple[float, float]:
    task_type = str(metric_payload.get("task_type", TASK_TYPE_MULTICLASS)).strip().lower()
    direction = _selection_direction_sign(task_type)
    score = float(_selection_value(metric_payload, split=split))
    tie_score = float(_selection_value(metric_payload, split=tie_break_split))
    return (direction * score, direction * tie_score)


@torch.no_grad()
def evaluate_node_label_predictions(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    train_mask: torch.Tensor | None,
    val_mask: torch.Tensor | None,
    test_mask: torch.Tensor | None,
    task_type: str | None = None,
    logits: torch.Tensor | None = None,
) -> dict[str, Any]:
    task = infer_task_type(labels) if task_type is None else str(task_type).strip().lower()
    metric_names = _TASK_TO_METRICS.get(task, _TASK_TO_METRICS[TASK_TYPE_MULTICLASS])
    metrics = {str(name): _empty_metric_block() for name in metric_names}

    pred_local = predictions
    if pred_local.device != labels.device:
        pred_local = pred_local.to(labels.device)
    labels_local = labels.view(-1).to(torch.long)

    logits_local = logits
    if logits_local is not None and logits_local.device != labels.device:
        logits_local = logits_local.to(labels.device)
    binary_score = None if logits_local is None else torch.sigmoid(_binary_logit_diff(logits_local))

    split_masks = {
        "train": train_mask,
        "val": val_mask,
        "test": test_mask,
    }
    for split_name, split_mask in split_masks.items():
        index = _resolve_index(
            split_mask,
            target_device=labels_local.device,
            labels=labels_local,
            use_all_when_none=False,
        )
        if index is None:
            continue

        y_true = labels_local[index].detach().cpu().numpy()
        y_pred = pred_local[index].detach().cpu().numpy()
        metrics["acc"][split_name] = float((pred_local[index] == labels_local[index]).float().mean().item())

        if task == TASK_TYPE_BINARY:
            y_true_binary = (y_true > 0).astype("int64")
            y_pred_binary = (y_pred > 0).astype("int64")
            metrics["precision"][split_name] = float(precision_score(y_true_binary, y_pred_binary, zero_division=0))

            if logits_local is not None:
                bce = compute_supervised_loss(
                    logits_local,
                    labels_local,
                    task_type=TASK_TYPE_BINARY,
                    mask=index,
                )
                metrics["bce_loss"][split_name] = float(bce.item())
                if binary_score is not None:
                    score_np = binary_score[index].detach().cpu().numpy()
                    if len(set(y_true_binary.tolist())) >= 2:
                        metrics["rocauc"][split_name] = float(roc_auc_score(y_true_binary, score_np))
            continue

        metrics["macro_f1"][split_name] = float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        )
        if logits_local is not None:
            ce = compute_supervised_loss(
                logits_local,
                labels_local,
                task_type=TASK_TYPE_MULTICLASS,
                mask=index,
            )
            metrics["ce_loss"][split_name] = float(ce.item())

    return _build_metric_payload(
        {
            "task_type": task,
            "selection": {
                "metric": selection_metric_name_for_task(task),
                "mode": selection_mode_for_task(task),
            },
            "metrics": metrics,
        }
    )


__all__ = [
    "TASK_TYPE_BINARY",
    "TASK_TYPE_MULTICLASS",
    "_build_metric_payload",
    "_format_metric_summary",
    "_metric_block",
    "_metric_display_name",
    "_selection_value",
    "compute_supervised_loss",
    "evaluate_node_label_predictions",
    "infer_task_type",
    "predict_node_labels_from_logits",
    "selection_metric_name_for_task",
    "selection_sort_key",
]
