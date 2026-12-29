"""Common utilities for isolated external foundation-model adapters."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor
    from torch_geometric.data import Data


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def configured_device(
    env: Mapping[str, str],
    *,
    environment_key: str,
    run_device: Any,
) -> str:
    configured = str(env.get(environment_key, "auto")).strip()
    if not configured or configured.lower() == "auto":
        return str(run_device)
    import torch

    def identity(value):
        device = torch.device(value)
        # CPU indices name the same device; each fresh worker defaults to logical CUDA 0.
        return device.type, None if device.type == "cpu" else (device.index or 0)

    if identity(configured) != identity(run_device):
        raise ValueError(
            f"{environment_key}={configured} differs from the requested device {run_device}. "
            f"Set {environment_key}=auto to follow --device."
        )
    return str(run_device)


def configured_timeout(
    env: Mapping[str, str],
    *,
    environment_key: str,
) -> int:
    value = int(str(env.get(environment_key, "0")).strip() or "0")
    if value < 0:
        raise RuntimeError(f"{environment_key} must be >= 0.")
    return value


def prepend_pythonpath(
    environ: Mapping[str, str],
    path: Path,
) -> dict[str, str]:
    child_env = dict(environ)
    value = str(path)
    existing = child_env.get("PYTHONPATH")
    child_env["PYTHONPATH"] = value if not existing else f"{value}{os.pathsep}{existing}"
    return child_env


def tail_text(text: str, *, max_lines: int = 40) -> str:
    return "\n".join(str(text or "").splitlines()[-max_lines:])


def mask_to_numpy(
    mask: Tensor | None,
    labels: Tensor,
    *,
    default: bool = False,
    labeled_only: bool = True,
) -> np.ndarray:
    import torch

    labels = labels.view(-1).detach().cpu().long()
    valid = labels >= 0
    if mask is None:
        selected = torch.full_like(valid, bool(default))
    else:
        mask = mask.detach().cpu()
        if mask.dtype == torch.bool:
            selected = mask.view(-1).clone()
        else:
            selected = torch.zeros_like(valid)
            indices = mask.view(-1).long()
            indices = indices[(indices >= 0) & (indices < int(valid.numel()))]
            selected[indices] = True
    return (selected & valid if labeled_only else selected).numpy().astype(bool)


def validate_icl_graph(
    graph: Data,
    labels: Tensor,
    *,
    method_name: str,
    num_classes: int,
    max_nodes: int | None = None,
) -> int:
    import torch

    if getattr(graph, "x", None) is None:
        raise RuntimeError(f"{method_name} requires graph.x node features.")
    if getattr(graph, "edge_index", None) is None:
        raise RuntimeError(f"{method_name} requires graph.edge_index.")
    num_nodes = int(getattr(graph, "num_nodes", graph.x.size(0)) or graph.x.size(0))
    if max_nodes is not None and max_nodes > 0 and num_nodes > max_nodes:
        raise RuntimeError(
            f"{method_name} attention is expensive; num_nodes={num_nodes} "
            f"exceeds graphpfn_max_nodes={max_nodes}."
        )
    valid_labels = labels.view(-1).detach().cpu().long()
    valid_labels = valid_labels[valid_labels >= 0]
    if valid_labels.numel() == 0:
        raise RuntimeError(f"{method_name} requires at least one visible label.")
    num_classes = int(num_classes)
    if bool((valid_labels >= num_classes).any()):
        raise RuntimeError(
            f"{method_name} expects contiguous class ids starting at 0; "
            f"got class values {torch.unique(valid_labels, sorted=True).tolist()}."
        )
    if num_classes < 2:
        raise RuntimeError(f"{method_name} requires at least two classes.")
    return num_classes


def fill_train_context_logits(
    logits: Tensor,
    labels: Tensor,
    train_mask: Tensor | None,
    *,
    num_classes: int,
    padding_value: float,
) -> Tensor:
    import torch

    target_width = int(num_classes)
    logits = logits.detach().cpu().to(torch.float32).clone()
    if logits.dim() == 1:
        logits = torch.stack((-logits, logits), dim=1)
    if logits.size(1) < target_width:
        padded = logits.new_full((logits.size(0), target_width), padding_value)
        padded[:, : logits.size(1)] = logits
        logits = padded
    elif logits.size(1) > target_width:
        logits = logits[:, :target_width].clone()

    labels = labels.view(-1).detach().cpu().long()
    train_bool = torch.from_numpy(mask_to_numpy(train_mask, labels)).bool()
    train_indices = train_bool.nonzero(as_tuple=False).view(-1)
    if train_indices.numel() == 0:
        return logits
    train_logits = logits.new_full((int(train_indices.numel()), target_width), -20.0)
    train_labels = labels.index_select(0, train_indices)
    valid = (train_labels >= 0) & (train_labels < target_width)
    if bool(valid.any()):
        rows = valid.nonzero(as_tuple=False).view(-1)
        train_logits[rows, train_labels[valid]] = 20.0
    logits.index_copy_(0, train_indices, train_logits)
    return logits
