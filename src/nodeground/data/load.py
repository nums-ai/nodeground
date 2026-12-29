"""Public dataset loading API."""

from __future__ import annotations

from copy import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

from torch_geometric.data import Data

from nodeground.data.backends.graph import (
    load_heterophilous_dataset_pyg,
    load_hf_tag_dataset_as_pyg,
    load_local_raw_dataset_as_pyg,
    load_ogb_dataset_as_pyg,
    load_pyg_dataset,
)
from nodeground.data.catalog import NodeClsDatasetRegistry, get_node_cls_dataset_registry
from nodeground.data.dataset_artifacts import DatasetArtifactError
from nodeground.data.dataset_identity import verify_dataset_identity
from nodeground.data.preprocessing import (
    apply_feature_adapter,
    ensure_feature_dtype,
    ensure_node_features,
    exclude_invalid_label_nodes_from_masks,
    preprocess_pyg_graph,
)
from nodeground.data.split_artifacts import benchmark_split_artifact_path
from nodeground.data.storage_paths import resolve_dataset_dir
from nodeground.data.splits import generate_ratio_splits_for_pyg_data
from nodeground.protocol import format_ratio_tag



GRAPH_SOURCE_LOADERS: dict[str, Callable[..., Data]] = {
    "pyg": load_pyg_dataset,
    "ogb": load_ogb_dataset_as_pyg,
    "hf_tag": load_hf_tag_dataset_as_pyg,
    "local_raw": load_local_raw_dataset_as_pyg,
    "heterophilous": load_heterophilous_dataset_pyg,
}


def _load_base_dataset(
    data_name: str, *, registry: NodeClsDatasetRegistry, local_files_only: bool = False,
) -> Data:
    entry = registry.get_dataset_entry(data_name)
    if entry is None:
        raise ValueError(f"Unknown dataset: {data_name}")
    loader_key = str(entry["loader"])
    if loader_key not in GRAPH_SOURCE_LOADERS:
        raise ValueError(f"Unsupported dataset loader key {loader_key!r} for dataset {data_name!r}.")
    dataset_dir = resolve_dataset_dir(
        graph_type=str(entry["graph_type"]), source=str(entry["source"]),
        dataset_name=data_name, storage=str(entry["storage"]),
    )
    return GRAPH_SOURCE_LOADERS[loader_key](
        data_name=data_name, registry=registry, dataset_dir=dataset_dir,
        local_files_only=local_files_only,
    )


def prepare_dataset(data_name: str) -> None:
    """Populate source caches before the measured graph loading phase."""
    registry = get_node_cls_dataset_registry()
    try:
        _load_base_dataset(data_name, registry=registry, local_files_only=True)
    except (FileNotFoundError, DatasetArtifactError):
        _load_base_dataset(data_name, registry=registry)


def _postprocess_loaded_dataset(
    data: Data,
    *,
    add_self_loop: bool,
    to_bidirected: bool,
    feature_adapter_mode: str,
    feature_adapter_dim: int,
    feature_adapter_seed: int | None,
    seed: int,
) -> Data:
    data = ensure_node_features(data)
    data = ensure_feature_dtype(data)
    data = exclude_invalid_label_nodes_from_masks(data)
    data = apply_feature_adapter(
        data,
        mode=str(feature_adapter_mode),
        out_dim=int(feature_adapter_dim),
        seed=int(seed if feature_adapter_seed is None else feature_adapter_seed),
    )
    data = preprocess_pyg_graph(data, add_self_loop=add_self_loop, to_bidirected=to_bidirected)
    return data


def load_dataset(
    data_name: str,
    split_index: int = 0,
    train_ratio: float = 0.5,
    val_ratio: float = 0.25,
    test_ratio: float = 0.25,
    add_self_loop: bool = True,
    to_bidirected: bool = True,
    seed: int = 42,
    feature_adapter_mode: str = "none",
    feature_adapter_dim: int = 256,
    feature_adapter_seed: int | None = None,
    split_artifact_path: str | Path | None = None,
    split_artifact_context: dict[str, str] | None = None,
    local_files_only: bool = False,
) -> Data:
    registry = get_node_cls_dataset_registry()
    data = _load_base_dataset(data_name, registry=registry, local_files_only=local_files_only)
    data = generate_ratio_splits_for_pyg_data(
        data, data_name,
        split_index=split_index,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_artifact_path=split_artifact_path,
        split_artifact_context=split_artifact_context,
    )
    if split_artifact_path is not None:
        # The released lock describes default graph preprocessing without a
        # feature adapter. Verify that view before intentional model transforms;
        # a shallow copy keeps large feature tensors shared and the input intact.
        canonical = ensure_feature_dtype(ensure_node_features(copy(data)))
        canonical = preprocess_pyg_graph(canonical, add_self_loop=True, to_bidirected=True)
        verify_dataset_identity(
            canonical, dataset=data_name,
            benchmark=str((split_artifact_context or {}).get("benchmark", "")),
        )
    data = _postprocess_loaded_dataset(
        data,
        add_self_loop=add_self_loop,
        to_bidirected=to_bidirected,
        feature_adapter_mode=feature_adapter_mode,
        feature_adapter_dim=feature_adapter_dim,
        feature_adapter_seed=feature_adapter_seed,
        seed=seed,
    )
    print(f"[Data] Split source: {getattr(data, 'split_source', 'unknown')} | index={split_index}")
    return data

def build_load_dataset_kwargs_from_args(
    args: Any,
    *,
    data_name: str,
    split_index: int = 0,
    seed: int | None = None,
) -> dict[str, Any]:
    resolved_seed = seed
    if resolved_seed is None:
        experiment_index = getattr(args, "experiment_index", None)
        if experiment_index is not None:
            resolved_seed = experiment_index.split_seed(
                dataset_name=str(data_name),
                train_ratio=float(getattr(args, "train_ratio", 0.5)),
                val_ratio=float(getattr(args, "val_ratio", 0.25)),
                test_ratio=float(getattr(args, "test_ratio", 0.25)),
            )
        else:
            resolved_seed = int(getattr(args, "seed", 42))
    kwargs = {
        "split_index": int(split_index),
        "train_ratio": float(getattr(args, "train_ratio", 0.5)),
        "val_ratio": float(getattr(args, "val_ratio", 0.25)),
        "test_ratio": float(getattr(args, "test_ratio", 0.25)),
        "seed": int(resolved_seed),
        "feature_adapter_mode": str(getattr(args, "feature_adapter_mode", "none")),
        "feature_adapter_dim": int(getattr(args, "feature_adapter_dim", 256)),
        "feature_adapter_seed": int(getattr(args, "feature_adapter_seed", 42)),
        "local_files_only": bool(getattr(args, "local_files_only", False)),
    }
    ratio_tag = format_ratio_tag(kwargs["train_ratio"], kwargs["val_ratio"], kwargs["test_ratio"])
    regime_by_ratio = {
        "tr0.10_va0.10_te0.80": "low-label",
        "tr0.50_va0.25_te0.25": "high-label",
    }
    label_regime = regime_by_ratio.get(ratio_tag)
    use_canonical_split = False
    if label_regime is not None and 0 <= int(split_index) <= 4:
        from nodeground.runtime.seeding import ExperimentIndex

        expected_seed = ExperimentIndex(int(split_index)).split_seed(
            dataset_name=str(data_name),
            train_ratio=float(kwargs["train_ratio"]),
            val_ratio=float(kwargs["val_ratio"]),
            test_ratio=float(kwargs["test_ratio"]),
        )
        use_canonical_split = int(resolved_seed) == int(expected_seed)
    if use_canonical_split:
        artifact_path = benchmark_split_artifact_path(
            benchmark="v1",
            label_regime=label_regime,
            dataset=str(data_name),
            local_files_only=kwargs["local_files_only"],
        )
        if artifact_path.is_file():
            kwargs["split_artifact_path"] = artifact_path
            kwargs["split_artifact_context"] = {
                "benchmark": "v1",
                "label_regime": label_regime,
            }
    if getattr(args, "require_fixed_split", False) and "split_artifact_path" not in kwargs:
        raise RuntimeError("Required fixed partition is missing; refusing to generate a replacement")
    return kwargs
