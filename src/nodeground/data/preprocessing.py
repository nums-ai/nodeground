"""Graph input preprocessing for labels, masks, features and edges."""

from __future__ import annotations

import hashlib
import logging
import math

import torch
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, coalesce, remove_self_loops, to_undirected

logger = logging.getLogger(__name__)


def filter_labels_by_min_class_count(
    labels: torch.Tensor,
    *,
    min_class_count: int,
    dataset_name: str,
    context: str,
    log_changes: bool = True,
) -> torch.Tensor:
    min_class_count = max(1, int(min_class_count))
    y = labels.view(-1).to(torch.long)
    if min_class_count <= 1:
        return y

    valid_mask = y >= 0
    valid_labels = y[valid_mask]
    if valid_labels.numel() == 0:
        return y

    class_ids, class_counts = torch.unique(valid_labels, sorted=True, return_counts=True)
    small_class_ids = class_ids[class_counts < min_class_count]
    if small_class_ids.numel() == 0:
        return y

    small_mask = torch.isin(y, small_class_ids)
    y = y.clone()
    y[small_mask] = -1

    remaining = y[y >= 0]
    if remaining.numel() > 0:
        remaining_uniq = torch.unique(remaining, sorted=True)
        y[y >= 0] = torch.bucketize(remaining, remaining_uniq, right=False).to(torch.long)

    if log_changes:
        logger.info(
            "Dataset %s: excluded %d node(s) across %d class(es) for %s (min_class_count=%d).",
            dataset_name,
            int(small_mask.sum().item()),
            int(small_class_ids.numel()),
            context,
            int(min_class_count),
        )
    return y


def normalize_node_labels(raw_y: torch.Tensor, node_count: int, dataset_name: str) -> torch.Tensor:
    if raw_y is None:
        raise ValueError(f"Dataset {dataset_name} has empty labels.")

    y = raw_y[:node_count]
    if y.dim() == 2:
        if y.size(1) == 1:
            y = y.view(-1)
        else:
            y = torch.argmax(y, dim=1)
    elif y.dim() > 2:
        raise ValueError(f"Unsupported label shape for {dataset_name}: {tuple(y.shape)}")
    else:
        y = y.view(-1)

    if y.numel() != node_count:
        raise ValueError(
            f"Label length mismatch for {dataset_name}: got {int(y.numel())}, expected {int(node_count)}"
        )

    if torch.is_floating_point(y):
        invalid_mask = torch.isnan(y)
        if bool(invalid_mask.any()):
            normalized = torch.full_like(y, -1, dtype=torch.long)
            valid = y[~invalid_mask].round().to(torch.long)
            if valid.numel() > 0:
                valid_non_negative = valid >= 0
                if bool(valid_non_negative.any()):
                    valid_uniq = torch.unique(valid[valid_non_negative], sorted=True)
                    remapped = torch.full_like(valid, -1, dtype=torch.long)
                    remapped[valid_non_negative] = torch.bucketize(
                        valid[valid_non_negative],
                        valid_uniq,
                        right=False,
                    ).to(torch.long)
                    normalized[~invalid_mask] = remapped
                normalized = filter_labels_by_min_class_count(
                    normalized,
                    min_class_count=2,
                    dataset_name=dataset_name,
                    context="base label preprocessing",
                )
            return normalized
        y = y.round().to(torch.long)
    else:
        y = y.to(torch.long)

    valid_mask = y >= 0
    if bool(valid_mask.any()):
        normalized = torch.full_like(y, -1, dtype=torch.long)
        uniq = torch.unique(y[valid_mask], sorted=True)
        normalized[valid_mask] = torch.bucketize(y[valid_mask], uniq, right=False).to(torch.long)
        y = normalized
        y = filter_labels_by_min_class_count(
            y,
            min_class_count=2,
            dataset_name=dataset_name,
            context="base label preprocessing",
        )
    return y


def exclude_invalid_label_nodes_from_masks(data: Data) -> Data:
    y = getattr(data, "y", None)
    if y is None:
        return data

    node_count = int(getattr(data, "num_nodes", 0) or 0)
    if node_count <= 0:
        return data

    y = y.view(-1)
    if y.numel() < node_count:
        return data

    invalid_node_mask = y[:node_count] < 0
    if not bool(invalid_node_mask.any()):
        return data

    def _apply_mask(attr_name: str) -> None:
        mask = getattr(data, attr_name, None)
        if not isinstance(mask, torch.Tensor) or mask.numel() == 0:
            return
        cleaned = mask.clone()
        if cleaned.ndim == 1 and cleaned.dtype == torch.bool:
            cleaned[:node_count] &= ~invalid_node_mask.to(cleaned.device)
        elif cleaned.ndim == 2 and cleaned.dtype == torch.bool:
            invalid = invalid_node_mask.to(cleaned.device).unsqueeze(1)
            cleaned[:node_count] &= ~invalid
        setattr(data, attr_name, cleaned)

    for attr_name in (
        "train_mask",
        "val_mask",
        "test_mask",
    ):
        _apply_mask(attr_name)

    return data


def ensure_node_features(data: Data) -> Data:
    feat = getattr(data, "x", None)
    if feat is None or feat.numel() == 0:
        data.x = torch.ones((data.num_nodes, 1), dtype=torch.float32)
    return data


def ensure_feature_dtype(data: Data, dtype: torch.dtype = torch.float32) -> Data:
    feat = getattr(data, "x", None)
    if feat is not None and feat.dtype != dtype:
        data.x = feat.to(dtype=dtype)
    return data


def canonicalize_feature_adapter_mode(mode: str) -> str:
    canon = str(mode).strip().lower()
    if canon not in {"none", "fixed_rp"}:
        raise ValueError(f"Unsupported feature_adapter_mode='{mode}'. Use 'none' or 'fixed_rp'.")
    return canon


def _stable_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**31 - 1)


def _fixed_random_projection_matrix(
    in_dim: int,
    out_dim: int,
    *,
    base_seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_stable_seed(base_seed, in_dim, out_dim, "fixed_rp"))
    matrix = torch.randn((in_dim, out_dim), generator=generator, dtype=torch.float32)
    matrix = matrix / math.sqrt(max(1, int(in_dim)))
    return matrix.to(device=device, dtype=dtype)


def apply_feature_adapter(
    data: Data,
    *,
    mode: str,
    out_dim: int,
    seed: int,
) -> Data:
    canon = canonicalize_feature_adapter_mode(mode)
    if canon == "none":
        return data

    x = getattr(data, "x", None)
    if x is None or x.dim() != 2:
        return data
    in_dim = int(x.size(1))
    out_dim = int(out_dim)
    if out_dim <= 0 or out_dim == in_dim:
        return data

    proj = _fixed_random_projection_matrix(
        in_dim,
        out_dim,
        base_seed=int(seed),
        device=x.device,
        dtype=x.dtype,
    )
    data.x = x @ proj
    return data


def preprocess_pyg_graph(data: Data, add_self_loop: bool, to_bidirected: bool) -> Data:
    edge_index = getattr(data, "edge_index", None)
    if edge_index is None:
        return data

    edge_index, _ = remove_self_loops(edge_index)
    edge_index = coalesce(edge_index)
    if to_bidirected:
        edge_index = to_undirected(edge_index, num_nodes=data.num_nodes)
    if add_self_loop:
        edge_index, _ = add_self_loops(edge_index, num_nodes=data.num_nodes)
    data.edge_index = edge_index
    return data


__all__ = [
    "apply_feature_adapter",
    "canonicalize_feature_adapter_mode",
    "ensure_feature_dtype",
    "ensure_node_features",
    "exclude_invalid_label_nodes_from_masks",
    "filter_labels_by_min_class_count",
    "normalize_node_labels",
    "preprocess_pyg_graph",
]
