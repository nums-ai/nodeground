"""Ratio-based split generation helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from nodeground.data.preprocessing import filter_labels_by_min_class_count
from nodeground.protocol import format_ratio_tag
from nodeground.data.split_artifacts import load_benchmark_split_artifact

logger = logging.getLogger(__name__)


def _masks_partition_valid_labels(
    masks: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    n_nodes: int,
    labels: torch.Tensor,
) -> bool:
    labels_cpu = labels.view(-1).to(device="cpu", dtype=torch.long)
    if labels_cpu.numel() != int(n_nodes):
        return False

    normalized_masks: list[torch.Tensor] = []
    for mask in masks:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 1:
            return False
        if mask.numel() != int(n_nodes):
            return False
        normalized_masks.append(mask.to(device="cpu"))

    train_mask, val_mask, test_mask = normalized_masks
    if bool((train_mask & val_mask).any()):
        return False
    if bool((train_mask & test_mask).any()):
        return False
    if bool((val_mask & test_mask).any()):
        return False

    valid_mask = labels_cpu >= 0
    return torch.equal(train_mask | val_mask | test_mask, valid_mask)


def _candidate_min_class_counts(labels: torch.Tensor) -> list[int]:
    labels_flat = labels.view(-1).to(torch.long)
    valid_labels = labels_flat[labels_flat >= 0]
    if valid_labels.numel() == 0:
        return [2]
    _, class_counts = torch.unique(valid_labels, sorted=True, return_counts=True)
    candidates = {2}
    for count in class_counts.tolist():
        candidates.add(max(2, int(count) + 1))
    return sorted(candidates)


def _train_test_split_strict(
    indices: np.ndarray,
    *,
    test_size: float,
    seed: int,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left, right = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )
    return left, right


def _strict_ratio_split_indices(
    labels: torch.Tensor,
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels_flat = labels.view(-1).to(torch.long)
    labels_np = labels_flat.detach().cpu().numpy()
    valid_mask = labels_np >= 0
    valid_indices = np.flatnonzero(valid_mask)
    valid_labels_np = labels_np[valid_mask]

    if valid_indices.size == 0:
        raise ValueError("no valid labels")
    if float(train_ratio) <= 0.0 or float(val_ratio) <= 0.0 or float(test_ratio) <= 0.0:
        raise ValueError("ratios must all be > 0")

    remaining_ratio = float(val_ratio) + float(test_ratio)
    if remaining_ratio <= 0.0:
        raise ValueError("val_ratio + test_ratio must be > 0")
    val_in_remaining = float(val_ratio) / remaining_ratio

    train_idx, rem_idx = _train_test_split_strict(
        valid_indices,
        test_size=1.0 - float(train_ratio),
        seed=int(seed),
        labels=valid_labels_np,
    )
    val_idx, test_idx = _train_test_split_strict(
        rem_idx,
        test_size=1.0 - float(val_in_remaining),
        seed=int(seed),
        labels=labels_np[rem_idx],
    )
    return train_idx, val_idx, test_idx


def prepare_labels_for_ratio_split(
    labels: torch.Tensor,
    *,
    data_name: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> tuple[torch.Tensor, int]:
    labels_flat = labels.view(-1).to(torch.long)
    last_exc: ValueError | None = None
    chosen_threshold: int | None = None
    context = (
        f"ratio split "
        f"tr{float(train_ratio):.2f}/va{float(val_ratio):.2f}/te{float(test_ratio):.2f}"
    )

    for min_class_count in _candidate_min_class_counts(labels_flat):
        candidate_labels = filter_labels_by_min_class_count(
            labels_flat,
            min_class_count=min_class_count,
            dataset_name=data_name,
            context=context,
            log_changes=False,
        )
        try:
            _strict_ratio_split_indices(
                candidate_labels,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )
            chosen_threshold = int(min_class_count)
            break
        except ValueError as exc:
            last_exc = exc

    if chosen_threshold is None:
        if last_exc is None:
            raise ValueError(f"Dataset {data_name} has no valid labels available for {context}.")
        raise last_exc

    prepared_labels = filter_labels_by_min_class_count(
        labels_flat,
        min_class_count=chosen_threshold,
        dataset_name=data_name,
        context=context,
        log_changes=chosen_threshold > 2,
    )
    return prepared_labels, int(chosen_threshold)


def validate_ratio_split_feasibility(
    *,
    labels: torch.Tensor,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> tuple[bool, str]:
    try:
        prepared_labels, min_class_count = prepare_labels_for_ratio_split(
            labels,
            data_name="validation",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        train_idx, _val_idx, _test_idx = _strict_ratio_split_indices(
            prepared_labels,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        valid_nodes = int((prepared_labels >= 0).sum().item())
    except ValueError as exc:
        return False, str(exc)

    return (
        True,
        f"ok (labeled_nodes={valid_nodes}, train_nodes={len(train_idx)}, min_class_count={int(min_class_count)})",
    )


def load_or_generate_ratio_split_masks(
    *,
    n_nodes: int,
    labels: torch.Tensor,
    data_name: str,
    split_index: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
    split_artifact_path: str | Path | None = None,
    split_artifact_context: dict[str, str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, int]:
    split_id = int(split_index)
    prepared_labels, min_class_count = prepare_labels_for_ratio_split(
        labels,
        data_name=data_name,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    ratio_tag = format_ratio_tag(train_ratio, val_ratio, test_ratio)
    derived_seed = int(seed)

    if split_artifact_path is not None:
        context = dict(split_artifact_context or {})
        logger.info(
            "Loading canonical benchmark split for %s idx%03d from %s",
            data_name,
            split_id,
            split_artifact_path,
        )
        train_mask, val_mask, test_mask = load_benchmark_split_artifact(
            split_artifact_path,
            benchmark=str(context.get("benchmark", "")),
            label_regime=str(context.get("label_regime", "")),
            dataset=data_name,
            ratio_tag=ratio_tag,
            split_index=split_id,
            split_seed=derived_seed,
            n_nodes=n_nodes,
        )
        if not _masks_partition_valid_labels(
            (train_mask, val_mask, test_mask),
            n_nodes=n_nodes,
            labels=prepared_labels,
        ):
            raise ValueError(
                f"Canonical benchmark split is incompatible with the current labels: "
                f"{split_artifact_path}/idx{split_id:03d}."
            )
        return train_mask, val_mask, test_mask, derived_seed, prepared_labels, int(min_class_count)

    logger.info(
        "Generating ratio split for %s with train/val/test = %.2f/%.2f/%.2f",
        data_name,
        float(train_ratio),
        float(val_ratio),
        float(test_ratio),
    )
    if int((prepared_labels >= 0).sum().item()) == 0:
        raise ValueError(f"Dataset {data_name} has no valid labels available for ratio split generation.")
    train_idx, val_idx, test_idx = _strict_ratio_split_indices(
        prepared_labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=derived_seed,
    )

    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    return train_mask, val_mask, test_mask, int(derived_seed), prepared_labels, int(min_class_count)


def generate_ratio_splits_for_pyg_data(
    data: Data,
    data_name: str,
    split_index: int,
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
    split_artifact_path: str | Path | None = None,
    split_artifact_context: dict[str, str] | None = None,
) -> Data:
    train_mask, val_mask, test_mask, derived_seed, prepared_labels, _ = load_or_generate_ratio_split_masks(
        n_nodes=int(data.num_nodes),
        labels=data.y.view(-1),
        data_name=data_name,
        split_index=split_index,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        split_artifact_path=split_artifact_path,
        split_artifact_context=split_artifact_context,
    )

    data.y = prepared_labels.to(device=data.y.device, dtype=data.y.dtype)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data.split_source = "benchmark-artifact" if split_artifact_path is not None else "random"
    data.split_seed = int(derived_seed)
    return data


__all__ = [
    "generate_ratio_splits_for_pyg_data",
    "load_or_generate_ratio_split_masks",
    "prepare_labels_for_ratio_split",
    "validate_ratio_split_feasibility",
]
