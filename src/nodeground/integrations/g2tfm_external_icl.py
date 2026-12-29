#!/usr/bin/env python
"""Run frozen G2T-FM TabPFNv2 ICL inference from the official environment."""

from __future__ import annotations

if __package__:
    from .ecoc import generate_ecoc_codebook, aggregate_ecoc_logits
else:
    from ecoc import generate_ecoc_codebook, aggregate_ecoc_logits

import argparse
import csv
import importlib
import json
import os
import re
import shutil
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

G2TFM_ECOC_ALPHABET_SIZE = 10
G2TFM_ECOC_REDUNDANCY = 4
G2TFM_ECOC_RETRIES = 50
G2TFM_EPS_PROBA = 1.0e-12
G2TFM_LOGIT_FLOOR = -1.0e9
G2TFM_SDPA_OFFICIAL = "official_flash_efficient"
G2TFM_SDPA_MATH = "math"
_ORIGINAL_SDPA_KERNEL = torch.nn.attention.sdpa_kernel


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _find_g2tfm_repo_root(root: Path) -> Path:
    root = Path(root)
    candidates = (
        [root, *[path for path in root.iterdir() if path.is_dir()]] if root.exists() else []
    )
    for candidate in candidates:
        if (
            (candidate / "bin" / "g2t_tabpfnv2.py").exists()
            and (candidate / "lib" / "graph" / "data.py").exists()
            and (candidate / "pyproject.toml").exists()
        ):
            return candidate
    raise RuntimeError(f"Could not find G2T-FM source tree under {root}.")


def _sanitize_dataset_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(name).strip().lower()).strip("-")
    return f"node-ground-{cleaned or 'dataset'}"


def _graphland_task_name(task_type: str) -> str:
    return (
        "node_binary_classification"
        if str(task_type) == "binary"
        else "node_multiclass_classification"
    )


def write_graphland_dataset(
    dataset_dir: Path,
    *,
    dataset_name: str,
    x: np.ndarray,
    edge_index: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    task_type: str,
) -> Path:
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32)
    edge_index = np.asarray(edge_index, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    train_mask = np.asarray(train_mask, dtype=bool)
    val_mask = np.asarray(val_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)
    feature_names = [f"f{i}" for i in range(int(x.shape[1]))]

    with (dataset_dir / "features.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["node_id", *feature_names])
        for node_idx, row in enumerate(x.tolist()):
            writer.writerow([int(node_idx), *[float(value) for value in row]])

    with (dataset_dir / "targets.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["node_id", "target"])
        for node_idx, label in enumerate(labels.tolist()):
            writer.writerow([int(node_idx), "" if int(label) < 0 else int(label)])

    with (dataset_dir / "split_masks_RL.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["node_id", "train", "val", "test"])
        for node_idx in range(int(x.shape[0])):
            writer.writerow(
                [
                    int(node_idx),
                    int(bool(train_mask[node_idx])),
                    int(bool(val_mask[node_idx])),
                    int(bool(test_mask[node_idx])),
                ]
            )

    with (dataset_dir / "edgelist.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["source", "target"])
        if edge_index.size:
            for src, dst in edge_index.T.tolist():
                writer.writerow([int(src), int(dst)])

    info = {
        "dataset_name": str(dataset_name),
        "task": _graphland_task_name(task_type),
        "metric": "roc_auc" if str(task_type) == "binary" else "accuracy",
        "target_name": "target",
        "numerical_features_names": feature_names,
        "num_features_names": feature_names,
        "fraction_features_names": [],
        "proportion_features_names": [],
        "categorical_features_names": [],
        "cat_features_names": [],
        "graph_is_directed": False,
        "graph_is_weighted": False,
        "has_unlabeled_nodes": bool(np.any(labels < 0)),
        "has_nans_in_num_features": False,
    }
    (dataset_dir / "info.yaml").write_text(
        json.dumps(info, indent=2, sort_keys=True), encoding="utf-8"
    )
    return dataset_dir


def _register_graphland_dataset(
    graph_data_module: Any, dataset_name: str, *, task_type: str
) -> None:
    for attr in ("GRAPHLAND_DATASETS", "PREDEFINED_SPLIT_DATASETS", "HETEROGENEOUS_DATASETS"):
        values = getattr(graph_data_module, attr)
        if dataset_name not in values:
            values.append(dataset_name)
    if str(task_type) == "binary":
        values = graph_data_module.BINCLASS_DATASETS
    else:
        values = graph_data_module.MULTICLASS_DATASETS
    if dataset_name not in values:
        values.append(dataset_name)


def _link_checkpoint_for_official_code(work_dir: Path, checkpoint_path: Path) -> Path:
    project_dir = Path(work_dir) / "project"
    checkpoints_dir = project_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoints_dir / "tabpfn-v2-classifier.ckpt"
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        target.symlink_to(Path(checkpoint_path).resolve())
    except OSError:
        shutil.copyfile(Path(checkpoint_path), target)
    return project_dir


def _patch_official_project_dir(project_dir: Path, *, device: torch.device) -> None:
    lib = importlib.import_module("lib")
    util = importlib.import_module("lib.util")
    for module in (lib, util):
        module.PROJECT_DIR = Path(project_dir)
        module.CACHE_DIR = Path(project_dir) / "cache"
        module.DATA_DIR = Path(project_dir) / "data"
        module.EXP_DIR = Path(project_dir) / "exp"
    Path(project_dir, "cache").mkdir(parents=True, exist_ok=True)
    lib.get_device = lambda: device
    util.get_device = lambda: device


def _patch_official_target_metadata(graph_data_module: Any, *, num_classes: int) -> None:
    def _compute_n_classes(self):
        assert self.is_binclass or self.is_classification
        return int(num_classes)

    def _mask_labeled_context(labels, masks):
        labeled = ~np.isnan(labels)
        for part in ("train", "val"):
            masks[part] = masks[part] & labeled

    # Query targets are unavailable to the model; their nodes still need predictions.
    graph_data_module.GraphTask.compute_n_classes = _compute_n_classes
    graph_data_module._mask_labeled_nodes = _mask_labeled_context


def _patch_official_sdpa_kernel(sdpa_backend: str) -> str:
    requested = str(sdpa_backend or G2TFM_SDPA_OFFICIAL).strip().lower()
    if requested != G2TFM_SDPA_MATH:
        return G2TFM_SDPA_OFFICIAL

    def _math_sdpa_kernel(_backends=None, *args, **kwargs):
        del _backends, args, kwargs
        return _ORIGINAL_SDPA_KERNEL([torch.nn.attention.SDPBackend.MATH])

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.nn.attention.sdpa_kernel = _math_sdpa_kernel
    return G2TFM_SDPA_MATH


def _official_config(
    config: Mapping[str, Any],
    *,
    dataset_dir: Path,
    task_type: str,
    num_nodes: int,
    shuffle_labels: bool | None = None,
) -> dict[str, Any]:
    g2t = dict(config.get("g2tfm", {}) or {})
    graph_encodings = dict(g2t.get("graph_encodings", {}) or {})
    if "lap_pe" in graph_encodings:
        lap_cfg = dict(graph_encodings["lap_pe"])
        lap_cfg["k"] = max(1, min(int(lap_cfg.get("k", 14)), max(int(num_nodes) - 2, 1)))
        graph_encodings["lap_pe"] = lap_cfg
    data_config = {
        "cache": False,
        "path": str(dataset_dir),
        "setting": "transductive",
        "num_policy": str(config.get("g2tfm_num_policy", g2t.get("g2tfm_num_policy", "standard"))),
        "internal_split_name": "RL",
        "graph_encodings": graph_encodings,
        "nfa": dict(g2t.get("nfa", {"num_modes": ["mean"]})),
    }
    official = {
        "seed": int(config.get("seed", 0)),
        "patience": int(config.get("g2tfm_patience", 16)),
        "amp": _as_bool(config.get("g2tfm_amp", True)),
        "n_epochs": 0,
        "batch_size": int(config.get("g2tfm_batch_size", 1)),
        "epoch_size": int(config.get("g2tfm_epoch_size", 10)),
        "min_train_ratio": float(config.get("g2tfm_min_train_ratio", 0.75)),
        "seq_len_pred": int(config.get("g2tfm_seq_len_pred", 1024)),
        "finetune_mode": "none",
        "parameter_statistics": False,
        "tabpfn": {
            "untie_pos_embeddings": False,
            "untie_value_embeddings": False,
            "shuffle_labels": bool(str(task_type) != "binary")
            if shuffle_labels is None
            else bool(shuffle_labels),
            "tabpfn_config": {
                "nhead": 6,
                "emsize": 192,
                "nlayers": 12,
                "nhid_factor": 4,
            },
            "num_embeddings": {"type": "LinearEmbeddings"},
        },
        "optimizer": {"type": "AdamW", "lr": 0.0003, "weight_decay": 0.0},
        "data": data_config,
    }
    pearl = dict(g2t.get("pearl", {}) or {})
    if bool(pearl.get("enabled", True)):
        official["pearl"] = {
            "batch_size": int(pearl.get("batch_size", 8)),
            "output_dim": int(pearl.get("output_dim", 16)),
            "backbone": dict(pearl.get("backbone", {})),
        }
    return official


def _standardize_features(features: torch.Tensor) -> torch.Tensor:
    scale = features.std(0)
    constant = scale == 0
    normalized = (features - features.mean(0)) / scale.masked_fill(constant, 1)
    return normalized.masked_fill(constant, 0)


# Frozen inference adapted from G2T-FM bin/g2t_tabpfnv2.py at
# abae6de82d159cdcb6f50a9933402a6a33108543, Copyright (c) 2025 Yandex LLC.
# Apache-2.0; see models/licenses/G2TFM-LICENSE and G2TFM-v0.1.0-NOTICE.
# Modified to standardize constant features safely and omit gradient training.
def _run_frozen_inference(
    official: Any, graph_data: Any, lib: Any, config: Mapping[str, Any], device: torch.device
) -> tuple[dict[str, np.ndarray], int]:
    official.delu.random.seed(config["seed"])
    dataset = graph_data.build_dataset(**config["data"])
    official.preprocess_targets(dataset, config)
    base_features = official.preprocess_tabpfn_features(dataset, config)
    dataset = dataset.to_torch(device)
    base_features = torch.tensor(base_features, device=device)
    labels_train = dataset.data["labels"][dataset.data["masks"]["train"]].to(
        dtype=torch.float32, device=device
    )
    tabpfn = official.TabPFN2(
        n_num_features=1,
        n_bin_features=0,
        cat_cardinalities=0,
        n_classes=dataset.task.compute_n_classes(),
        is_regression=False,
        affine_layer_norm=False,
        **config["tabpfn"],
        bins=None,
    ).to(device)
    models = torch.nn.ModuleList([tabpfn])
    pearl = official.PEARL(**config["pearl"]) if "pearl" in config else None
    if pearl is not None:
        models.append(pearl)
    num_parameters = int(lib.deep.get_n_parameters(models))
    models.to(device).eval()
    amp_enabled = (
        bool(config["amp"]) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    )
    idx_train = torch.arange(dataset.size("train"), device=device).unsqueeze(0)

    @torch.inference_mode()
    @torch.autocast(
        device.type, enabled=amp_enabled, dtype=torch.bfloat16 if amp_enabled else None
    )
    def apply_model(part: str, idx: torch.Tensor) -> torch.Tensor:
        features = [base_features]
        if pearl is not None:
            features.append(pearl(dataset.data["graph"]))
        features = _standardize_features(torch.cat(features, dim=-1))
        x_num = torch.cat(
            [features[dataset.data["masks"]["train"]][idx_train],
             features[dataset.data["masks"][part]][idx.unsqueeze(0)]],
            dim=1,
        )
        with torch.nn.attention.sdpa_kernel(
            [torch.nn.attention.SDPBackend.FLASH_ATTENTION,
             torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]
        ):
            return tabpfn.forward(
                x_num=x_num, x_cat=None, y_train=labels_train[idx_train]
            ).float()

    batch_size = 4096
    predictions = {}
    for part in ("train", "val", "test"):
        while batch_size:
            try:
                batches = []
                for idx in torch.arange(dataset.size(part), device=device).split(batch_size):
                    batches.append(apply_model(part, idx).squeeze(0))
                predictions[part] = torch.cat(batches).cpu().numpy()
            except RuntimeError as error:
                if not lib.is_oom_exception(error):
                    raise
                batch_size //= 2
                batches.clear()
                official.delu.cuda.free_memory()
            else:
                break
        if not batch_size:
            raise RuntimeError("G2T-FM cannot predict even with eval_batch_size=1.")
    predictions = {
        part: official.scipy.special.softmax(values, axis=-1)
        for part, values in predictions.items()
    }
    if dataset.task.is_binclass:
        predictions = {part: values[..., 1] for part, values in predictions.items()}
    return predictions, num_parameters


def _run_official_once(
    *,
    work_dir: Path,
    config: Mapping[str, Any],
    x_np: np.ndarray,
    edge_index_np: np.ndarray,
    labels_np: np.ndarray,
    train_mask_np: np.ndarray,
    val_mask_np: np.ndarray,
    test_mask_np: np.ndarray,
    dataset_suffix: str,
    task_type: str,
    output_width: int,
    shuffle_labels: bool | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    source_dir = _find_g2tfm_repo_root(Path(config["source_dir"]))
    source_dir_str = str(source_dir)
    if source_dir_str not in sys.path:
        sys.path.insert(0, source_dir_str)
    importlib.invalidate_caches()
    os.chdir(source_dir)

    requested_device = torch.device(str(config.get("device", "cpu")))
    device = (
        requested_device
        if requested_device.type == "cuda" and torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
        # Avoid upstream DataParallel's ModuleList indexing bug by exposing
        # one device in this per-run worker.
        torch.cuda.device_count = lambda: 1  # type: ignore[method-assign]
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    project_dir = _link_checkpoint_for_official_code(work_dir, Path(config["checkpoint_path"]))
    _patch_official_project_dir(project_dir, device=device)

    graph_data = importlib.import_module("lib.graph.data")
    g2t_main = importlib.import_module("bin.g2t_tabpfnv2")
    lib = importlib.import_module("lib")
    _patch_official_target_metadata(graph_data, num_classes=int(output_width))
    _patch_official_sdpa_kernel(
        str(config.get("g2tfm_sdpa_backend", G2TFM_SDPA_OFFICIAL))
    )

    dataset_name = _sanitize_dataset_name(f"{config['dataset_name']}-{dataset_suffix}")
    dataset_dir = Path(work_dir) / "graphland" / dataset_name
    write_graphland_dataset(
        dataset_dir,
        dataset_name=dataset_name,
        x=x_np,
        edge_index=edge_index_np,
        labels=labels_np,
        train_mask=train_mask_np,
        val_mask=val_mask_np,
        test_mask=test_mask_np,
        task_type=task_type,
    )
    _register_graphland_dataset(graph_data, dataset_name, task_type=task_type)

    output_dir = Path(work_dir) / "official_outputs" / dataset_suffix
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    official_config = _official_config(
        config,
        dataset_dir=dataset_dir,
        task_type=task_type,
        num_nodes=int(x_np.shape[0]),
        shuffle_labels=shuffle_labels,
    )
    predictions_by_part, num_parameters = _run_frozen_inference(
        g2t_main, graph_data, lib, official_config, device
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    lib.dump_predictions(output_dir, predictions_by_part)

    probs = np.full(
        (int(x_np.shape[0]), int(output_width)), 1.0 / float(max(output_width, 1)), dtype=np.float64
    )
    for part, mask in (("train", train_mask_np), ("val", val_mask_np), ("test", test_mask_np)):
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        part_predictions = np.asarray(predictions_by_part[part], dtype=np.float64)
        if part_predictions.ndim == 1:
            part_probs = np.stack([1.0 - part_predictions, part_predictions], axis=1)
        else:
            part_probs = part_predictions
        if part_probs.shape[1] < int(output_width):
            padded = np.full(
                (part_probs.shape[0], int(output_width)), G2TFM_EPS_PROBA, dtype=np.float64
            )
            padded[:, : part_probs.shape[1]] = part_probs
            part_probs = padded
        probs[idx, :] = part_probs[:, : int(output_width)]
    probs = np.clip(probs, G2TFM_EPS_PROBA, 1.0)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), G2TFM_EPS_PROBA, None)

    metadata = {
        "num_parameters": num_parameters,
    }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        metadata["inference_gpu_peak_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated(device)
        )
    return probs.astype(np.float32, copy=False), metadata








def _compact_row_labels(
    row_labels: np.ndarray, row_codes_by_class: np.ndarray
) -> tuple[np.ndarray, dict[int, int], dict[int, int]]:
    codes = sorted(int(value) for value in np.unique(row_codes_by_class).tolist())
    code_to_compact = {code: idx for idx, code in enumerate(codes)}
    compact_to_code = {idx: code for code, idx in code_to_compact.items()}
    compact = np.full_like(row_labels, -1, dtype=np.int64)
    for code, idx in code_to_compact.items():
        compact[row_labels == int(code)] = int(idx)
    return compact, code_to_compact, compact_to_code


def _run_direct(
    *,
    work_dir: Path,
    config: Mapping[str, Any],
    x_np: np.ndarray,
    edge_index_np: np.ndarray,
    labels_np: np.ndarray,
    train_mask_np: np.ndarray,
    val_mask_np: np.ndarray,
    test_mask_np: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    task_type = "binary" if int(num_classes) == 2 else "multiclass"
    probs, metadata = _run_official_once(
        work_dir=work_dir,
        config=config,
        x_np=x_np,
        edge_index_np=edge_index_np,
        labels_np=labels_np,
        train_mask_np=train_mask_np,
        val_mask_np=val_mask_np,
        test_mask_np=test_mask_np,
        dataset_suffix="direct",
        task_type=task_type,
        output_width=int(num_classes),
    )
    logits = np.log(np.clip(probs[:, : int(num_classes)], G2TFM_EPS_PROBA, 1.0)).astype(
        np.float32, copy=False
    )
    return logits, metadata


def _run_ecoc(
    *,
    work_dir: Path,
    config: Mapping[str, Any],
    x_np: np.ndarray,
    edge_index_np: np.ndarray,
    labels_np: np.ndarray,
    train_mask_np: np.ndarray,
    val_mask_np: np.ndarray,
    test_mask_np: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    alphabet_size = int(config.get("ecoc_alphabet_size", G2TFM_ECOC_ALPHABET_SIZE))
    redundancy = int(config.get("ecoc_redundancy", G2TFM_ECOC_REDUNDANCY))
    codebook = generate_ecoc_codebook(
        int(num_classes),
        seed=int(config.get("seed", 0)),
        alphabet_size=alphabet_size,
        redundancy=redundancy,
    )
    valid_mask = labels_np >= 0
    row_probabilities: list[np.ndarray] = []
    peak_bytes = 0
    num_parameters = 0
    for row_idx, row_codes_by_class in enumerate(codebook):
        row_labels = np.full_like(labels_np, -1, dtype=np.int64)
        row_labels[valid_mask] = row_codes_by_class[labels_np[valid_mask]]
        train_codes = np.unique(row_labels[train_mask_np])
        if train_codes.size < 2:
            row_probabilities.append(
                np.full(
                    (int(x_np.shape[0]), alphabet_size),
                    1.0 / float(alphabet_size),
                    dtype=np.float32,
                )
            )
            continue
        compact_labels, _code_to_compact, compact_to_code = _compact_row_labels(
            row_labels, row_codes_by_class
        )
        compact_class_count = max(compact_to_code) + 1 if compact_to_code else 0
        task_type = "binary" if int(compact_class_count) == 2 else "multiclass"
        compact_probs, row_metadata = _run_official_once(
            work_dir=work_dir,
            config=config,
            x_np=x_np,
            edge_index_np=edge_index_np,
            labels_np=compact_labels,
            train_mask_np=train_mask_np,
            val_mask_np=val_mask_np,
            test_mask_np=test_mask_np,
            dataset_suffix=f"ecoc-row-{row_idx:03d}",
            task_type=task_type,
            output_width=int(compact_class_count),
            shuffle_labels=False,
        )
        expanded = np.full((int(x_np.shape[0]), alphabet_size), G2TFM_EPS_PROBA, dtype=np.float64)
        for compact_idx, code in compact_to_code.items():
            if int(code) < alphabet_size:
                expanded[:, int(code)] = compact_probs[:, int(compact_idx)]
        expanded = expanded / np.clip(expanded.sum(axis=1, keepdims=True), G2TFM_EPS_PROBA, None)
        row_probabilities.append(expanded.astype(np.float32, copy=False))
        peak_bytes = max(
            peak_bytes, int(row_metadata.get("inference_gpu_peak_allocated_bytes", 0) or 0)
        )
        num_parameters = max(num_parameters, int(row_metadata.get("num_parameters", 0) or 0))

    logits = aggregate_ecoc_logits(
        np.stack(row_probabilities, axis=0), codebook, alphabet_size=alphabet_size
    )
    train_classes = set(int(value) for value in np.unique(labels_np[train_mask_np]).tolist())
    unseen_train_classes = [
        int(class_idx) for class_idx in range(int(num_classes)) if class_idx not in train_classes
    ]
    if unseen_train_classes:
        logits[:, unseen_train_classes] = G2TFM_LOGIT_FLOOR
    metadata = {
        "num_parameters": int(num_parameters),
        "inference_gpu_peak_allocated_bytes": int(peak_bytes),
    }
    return logits.astype(np.float32, copy=False), metadata


def _run(work_dir: Path) -> None:
    config = json.loads((work_dir / "config.json").read_text(encoding="utf-8"))
    with np.load(work_dir / "input.npz") as payload:
        x_np = np.asarray(payload["x"], dtype=np.float32)
        edge_index_np = np.asarray(payload["edge_index"], dtype=np.int64)
        labels_np = np.asarray(payload["y"], dtype=np.int64)
        train_mask_np = np.asarray(payload["train_mask"], dtype=bool)
        val_mask_np = np.asarray(payload["val_mask"], dtype=bool)
        test_mask_np = np.asarray(payload["test_mask"], dtype=bool)

    num_classes = int(config["num_classes"])
    if num_classes <= int(config.get("ecoc_alphabet_size", G2TFM_ECOC_ALPHABET_SIZE)):
        logits, metadata = _run_direct(
            work_dir=work_dir,
            config=config,
            x_np=x_np,
            edge_index_np=edge_index_np,
            labels_np=labels_np,
            train_mask_np=train_mask_np,
            val_mask_np=val_mask_np,
            test_mask_np=test_mask_np,
            num_classes=num_classes,
        )
    else:
        logits, metadata = _run_ecoc(
            work_dir=work_dir,
            config=config,
            x_np=x_np,
            edge_index_np=edge_index_np,
            labels_np=labels_np,
            train_mask_np=train_mask_np,
            val_mask_np=val_mask_np,
            test_mask_np=test_mask_np,
            num_classes=num_classes,
        )

    predictions = np.asarray(logits).argmax(axis=1).astype(np.int64)
    np.savez_compressed(
        work_dir / "output.npz", logits=logits.astype(np.float32), predictions=predictions
    )
    (work_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _run(Path(args.work_dir))
    except Exception as exc:  # noqa: BLE001
        error_payload = {
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        try:
            (Path(args.work_dir) / "metadata.json").write_text(
                json.dumps(error_payload, indent=2), encoding="utf-8"
            )
        finally:
            print(error_payload["traceback"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
