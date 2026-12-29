#!/usr/bin/env python
"""Run frozen GraphPFN 1.3 ICL inference in the official environment."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

if __package__:
    from .graphpfn_checkpoints import resolve_limix_checkpoint
else:
    from graphpfn_checkpoints import resolve_limix_checkpoint


def _find_graphpfn_repo_root(root: Path) -> Path:
    root = Path(root)
    candidates = (
        [root, *[path for path in root.iterdir() if path.is_dir()]] if root.exists() else []
    )
    for candidate in candidates:
        if (candidate / "src" / "graphpfn" / "__init__.py").exists() and (
            candidate / "pyproject.toml"
        ).exists():
            return candidate
    raise RuntimeError(f"Could not find a GraphPFN 1.3 source tree under {root}.")


def _load_official_api(source_dir: Path) -> dict[str, Any]:
    source_dir = _find_graphpfn_repo_root(source_dir)
    source_path = str(source_dir / "src")
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    importlib.invalidate_caches()

    graphpfn = importlib.import_module("graphpfn")
    preprocessing = importlib.import_module("graphpfn.inference.preprocessing")
    model_module = importlib.import_module("graphpfn.model.graphpfn")
    dgl_module = importlib.import_module("dgl")
    limix_module = importlib.import_module("graphpfn.model.limix")
    base_checkpoint = resolve_limix_checkpoint(source_dir, local_files_only=True)
    limix_module._download_limix_checkpoint = lambda: str(base_checkpoint)
    return {
        "GraphDataset": graphpfn.GraphDataset,
        "GraphPFN": model_module.GraphPFN,
        "prepare_features_tensor": preprocessing.prepare_features_tensor,
        "prepare_graph": preprocessing.prepare_graph,
        "dgl": dgl_module,
    }


def _build_dgl_graph(api: Mapping[str, Any], edge_index_np: np.ndarray, *, num_nodes: int):
    edge_index = torch.as_tensor(edge_index_np, dtype=torch.int32)
    return api["dgl"].graph(
        (edge_index[0], edge_index[1]), num_nodes=int(num_nodes), idtype=torch.int32
    )


def _predict_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 1 or logits.size(-1) == 1:
        return (logits.view(-1) > 0).long()
    return logits.argmax(dim=-1).long()


def _graphpfn_min_ensemble_members(num_classes: int, *, alphabet_size: int = 10) -> int:
    num_classes = int(num_classes)
    alphabet_size = int(alphabet_size)
    if num_classes < 1:
        raise ValueError("GraphPFN ensemble member calculation requires at least one class.")
    if alphabet_size < 2:
        raise ValueError("GraphPFN ensemble alphabet_size must be at least 2.")
    if num_classes <= alphabet_size:
        return 1
    return max(
        math.ceil(math.log(num_classes, alphabet_size)),
        math.ceil(num_classes / max(alphabet_size - 1, 1)),
    )


def _fill_train_context_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    *,
    num_classes: int,
) -> torch.Tensor:
    target_width = int(num_classes)
    logits = logits.detach().cpu().to(torch.float32).clone()
    if logits.dim() == 1:
        logits = torch.stack((-logits, logits), dim=1)
    if logits.size(1) < target_width:
        padded = logits.new_zeros((logits.size(0), target_width))
        padded[:, : logits.size(1)] = logits
        logits = padded
    elif logits.size(1) > target_width:
        logits = logits[:, :target_width].clone()
    labels = labels.view(-1).detach().cpu().long()
    train_idx = train_mask.detach().cpu().bool().nonzero(as_tuple=False).view(-1)
    if train_idx.numel() > 0:
        train_logits = logits.new_full((int(train_idx.numel()), target_width), -20.0)
        train_labels = labels.index_select(0, train_idx)
        valid = (train_labels >= 0) & (train_labels < target_width)
        if bool(valid.any()):
            row_idx = valid.nonzero(as_tuple=False).view(-1)
            train_logits[row_idx, train_labels[valid]] = 20.0
        logits.index_copy_(0, train_idx, train_logits)
    return logits


def _build_official_dataset(
    api: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    x_np: np.ndarray,
    edge_index_np: np.ndarray,
    labels_np: np.ndarray,
    train_mask_np: np.ndarray,
    val_mask_np: np.ndarray,
    test_mask_np: np.ndarray,
):
    targets = labels_np.astype(np.float32, copy=True)
    targets[targets < 0] = np.nan
    return api["GraphDataset"](
        name=str(config["dataset_name"]),
        graph=_build_dgl_graph(
            api,
            edge_index_np,
            num_nodes=int(config.get("num_nodes", x_np.shape[0])),
        ),
        features={"other": x_np.astype(np.float32, copy=False)},
        targets=targets,
        masks={
            "train": train_mask_np.astype(bool, copy=False),
            "val": val_mask_np.astype(bool, copy=False),
            "test": test_mask_np.astype(bool, copy=False),
        },
        task_type=str(config.get("graphpfn_task_type", "multiclass")),
    )


def _seed_everything(seed: int, dgl_module: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dgl_module.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run(work_dir: Path) -> None:
    config = json.loads((work_dir / "config.json").read_text(encoding="utf-8"))
    with np.load(work_dir / "input.npz") as payload:
        x_np = np.asarray(payload["x"], dtype=np.float32)
        edge_index_np = np.asarray(payload["edge_index"], dtype=np.int64)
        labels_np = np.asarray(payload["y"], dtype=np.int64)
        train_mask_np = np.asarray(payload["train_mask"], dtype=bool)
        val_mask_np = np.asarray(payload["val_mask"], dtype=bool)
        test_mask_np = np.asarray(payload["test_mask"], dtype=bool)

    source_dir = _find_graphpfn_repo_root(Path(config["source_dir"]))
    os.chdir(source_dir)
    api = _load_official_api(source_dir)
    device = torch.device(str(config.get("device", "cpu")))
    seed = int(config.get("seed", 0))
    _seed_everything(seed, api["dgl"])

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    dataset = _build_official_dataset(
        api,
        config=config,
        x_np=x_np,
        edge_index_np=edge_index_np,
        labels_np=labels_np,
        train_mask_np=train_mask_np,
        val_mask_np=val_mask_np,
        test_mask_np=test_mask_np,
    )
    graph = api["prepare_graph"](dataset.graph).to(device)
    pca_dim = int(config.get("graphpfn_pca_dim", 64))
    features = api["prepare_features_tensor"](
        dataset.features,
        dataset.masks["train"],
        d_pca=(pca_dim if pca_dim > 0 else None),
        seed=seed,
    ).to(device)
    train_mask = torch.as_tensor(dataset.masks["train"], dtype=torch.bool, device=device)
    targets = torch.as_tensor(dataset.targets, dtype=torch.float32, device=device)
    y_train = targets[train_mask]
    num_classes = int(config["num_classes"])
    requested_ensemble_n_members = int(config.get("graphpfn_ensemble_n_members", 10))
    min_ensemble_n_members = _graphpfn_min_ensemble_members(num_classes)
    effective_ensemble_n_members = max(requested_ensemble_n_members, min_ensemble_n_members)

    model = (
        api["GraphPFN"]
        .from_pretrained(
            n_features=int(features.shape[1]),
            n_classes=num_classes,
            device=device,
            checkpoint=Path(str(config["checkpoint_path"])),
            model_kwargs={
                "n_random_features": int(config.get("graphpfn_n_random_features", 8)),
            },
            ensemble_kwargs={
                "n_members": effective_ensemble_n_members,
                "shuffle_features": bool(config.get("graphpfn_shuffle_features", True)),
                "shuffle_targets": bool(config.get("graphpfn_shuffle_targets", True)),
                "verbose": False,
            },
        )
        .eval()
        .to(device)
    )
    num_parameters = sum(int(param.numel()) for param in model.parameters())
    amp_enabled = (
        bool(config.get("graphpfn_amp", True))
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    autocast_kwargs: dict[str, Any] = {"device_type": device.type, "enabled": amp_enabled}
    if amp_enabled:
        autocast_kwargs["dtype"] = torch.bfloat16
    with torch.inference_mode(), torch.autocast(**autocast_kwargs):
        logits = model(
            graph=graph,
            features=features,
            y_train=y_train,
            train_mask=train_mask,
            task_type=dataset.task_type,
        )

    logits = _fill_train_context_logits(
        logits.detach().cpu(),
        torch.as_tensor(labels_np, dtype=torch.long),
        torch.as_tensor(train_mask_np, dtype=torch.bool),
        num_classes=num_classes,
    )
    predictions = _predict_from_logits(logits).detach().cpu().long()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        inference_gpu_peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
    else:
        inference_gpu_peak_allocated_bytes = 0

    np.savez_compressed(
        work_dir / "output.npz",
        logits=logits.numpy().astype(np.float32, copy=False),
        predictions=predictions.numpy().astype(np.int64, copy=False),
    )
    metadata = {
        "num_parameters": num_parameters,
        "inference_gpu_peak_allocated_bytes": inference_gpu_peak_allocated_bytes,
    }
    (work_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphpfn_external_icl.py")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _run(Path(args.work_dir))
        return 0
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
