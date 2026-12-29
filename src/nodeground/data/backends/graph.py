"""Source loaders for PyG, OGB, heterophilous, and local graph datasets."""

from __future__ import annotations

import ast
import csv
import io
import json
import logging
import os
import os.path as osp
from typing import BinaryIO

import numpy as np
import torch
import torch_geometric.datasets as pyg_datasets
from torch_geometric.data import Data

from nodeground.data.backends.common import cleanup_corrupted_archives, download_url, prepared_dataset_class
from nodeground.data.catalog import NodeClsDatasetRegistry
from nodeground.data.dataset_artifacts import (
    open_deezer_file,
    open_tag_file,
    resolve_curated_dataset_dir,
)
from nodeground.data.preprocessing import normalize_node_labels

logger = logging.getLogger(__name__)


def _encode_local_raw_labels(label_values: list[str], dataset_name: str) -> tuple[torch.Tensor, list[str] | None]:
    try:
        raw_y = torch.tensor([int(value) for value in label_values], dtype=torch.long)
    except (TypeError, ValueError):
        class_names = sorted({str(value) for value in label_values})
        label_to_index = {label: idx for idx, label in enumerate(class_names)}
        y = torch.tensor([label_to_index[str(value)] for value in label_values], dtype=torch.long)
        return y, class_names

    y = normalize_node_labels(raw_y, len(label_values), dataset_name)
    return y, None


def _load_tag_features(stream: BinaryIO) -> torch.Tensor:
    features = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(features, torch.Tensor):
        raise TypeError(f"Expected a TAG feature tensor in {stream.name}.")
    return features.to(dtype=torch.float32)


def _load_hf_tag_processed_data(
    *, data_name: str, processed: BinaryIO, features: torch.Tensor,
) -> Data:
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    # Six of the pinned PyG graphs also contain NumPy 1.x int64 arrays.
    # NumPy 2 moved _reconstruct, but the files still name the original path.
    if np.__version__.startswith("1."):
        from numpy.core.multiarray import _reconstruct
    else:
        from numpy._core.multiarray import _reconstruct

    allowed = [
        Data, DataEdgeAttr, DataTensorAttr, GlobalStorage,
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, np.dtypes.Int64DType,
    ]
    existing = torch.serialization.get_safe_globals()
    with torch.serialization.safe_globals([item for item in allowed if item not in existing]):
        loaded = torch.load(processed, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Data):
        raise TypeError(f"TAG dataset {data_name} expected PyG Data, got {type(loaded)!r}.")
    if getattr(loaded, "edge_index", None) is None or getattr(loaded, "y", None) is None:
        raise ValueError(f"TAG dataset {data_name} processed_data.pt must include edge_index and y.")

    edge_index = loaded.edge_index.long().contiguous()
    if edge_index.ndim != 2:
        raise ValueError(f"TAG dataset {data_name} edge_index must be 2-D, got {tuple(edge_index.shape)}.")
    if edge_index.size(0) != 2 and edge_index.size(1) == 2:
        edge_index = edge_index.t().contiguous()
    if edge_index.size(0) != 2:
        raise ValueError(f"TAG dataset {data_name} edge_index must have shape [2, E], got {tuple(edge_index.shape)}.")

    y = loaded.y
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y)
    y = y.view(-1).to(torch.long)
    num_nodes = int(y.numel())
    if int(features.size(0)) != num_nodes:
        raise ValueError(
            f"TAG dataset {data_name} feature rows ({int(features.size(0))}) "
            f"must match labels ({num_nodes})."
        )
    if edge_index.numel() > 0 and (int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes):
        raise ValueError(f"TAG dataset {data_name} has edge indices out of bounds for {num_nodes} nodes.")

    y = normalize_node_labels(y, num_nodes, data_name)
    return Data(x=features, edge_index=edge_index, y=y)


def _load_hf_tag_csv_neighbors(
    *, data_name: str, dataset_config: dict, csv_stream: BinaryIO, features: torch.Tensor,
) -> Data:
    node_id_column = str(dataset_config.get("node_id_column", "node_id"))
    label_column = str(dataset_config.get("label_column", "label"))
    neighbors_column = str(dataset_config.get("neighbors_column", "neighbor_ids"))

    rows: list[dict[str, str]] = []
    with io.TextIOWrapper(csv_stream, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"TAG dataset {data_name} has no rows in {csv_stream.name}.")

    original_node_ids = sorted({int(row[node_id_column]) for row in rows})
    id_to_index = {node_id: idx for idx, node_id in enumerate(original_node_ids)}
    num_nodes = len(original_node_ids)

    ordered_rows: list[dict[str, str] | None] = [None] * num_nodes
    for row in rows:
        idx = id_to_index[int(row[node_id_column])]
        ordered_rows[idx] = row
    if any(row is None for row in ordered_rows):
        raise ValueError(f"TAG dataset {data_name} has missing node rows after node-id remapping.")

    labels = torch.tensor(
        [int(row[label_column]) for row in ordered_rows if row is not None],
        dtype=torch.long,
    )
    y = normalize_node_labels(labels, num_nodes, data_name)

    edges: list[list[int]] = []
    for row in ordered_rows:
        assert row is not None
        src = id_to_index[int(row[node_id_column])]
        neighbors_raw = str(row[neighbors_column]).strip()
        neighbors = ast.literal_eval(neighbors_raw) if neighbors_raw else []
        for dst_original in neighbors:
            dst = id_to_index.get(int(dst_original))
            if dst is None:
                raise ValueError(
                    f"TAG dataset {data_name} has neighbor id {dst_original} "
                    "that is missing from node rows."
                )
            edges.append([src, dst])

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    if int(features.size(0)) != num_nodes:
        if int(features.size(0)) > max(original_node_ids):
            gather_ids = torch.tensor(original_node_ids, dtype=torch.long)
            features = features[gather_ids]
        else:
            raise ValueError(
                f"TAG dataset {data_name} feature rows ({int(features.size(0))}) "
                f"must match remapped nodes ({num_nodes})."
            )

    return Data(x=features, edge_index=edge_index, y=y)


def load_hf_tag_dataset_as_pyg(
    *,
    data_name: str,
    registry: NodeClsDatasetRegistry,
    dataset_dir: str,
    local_files_only: bool = False,
) -> Data:
    dataset_config = registry.data_sources["hf_tag"][data_name]

    def verified(key: str):
        filename = f"{dataset_config['hf_subdir']}/{dataset_config[key]}"
        return open_tag_file(dataset_dir, filename, local_files_only=local_files_only)

    format_type = dataset_config["format"]
    if format_type == "processed_data":
        with verified("processed_file") as graph, verified("feature_file") as features:
            return _load_hf_tag_processed_data(
                data_name=data_name, processed=graph, features=_load_tag_features(features),
            )
    if format_type == "csv_neighbors":
        with verified("csv_file") as graph, verified("feature_file") as features:
            return _load_hf_tag_csv_neighbors(
                data_name=data_name, dataset_config=dataset_config, csv_stream=graph,
                features=_load_tag_features(features),
            )
    raise ValueError(f"Unsupported TAG format={format_type!r} for {data_name}.")


def _load_local_raw_npz(
    data_name: str, dataset_config: dict[str, object], stream: BinaryIO,
) -> Data:
    edges_key = str(dataset_config.get("edges_key", "edges"))
    features_key = str(dataset_config.get("features_key", "features"))
    targets_key = str(dataset_config.get("targets_key", "target"))
    with np.load(stream, allow_pickle=False) as raw:
        required = {edges_key, features_key, targets_key}
        missing = required.difference(raw.files)
        if missing:
            raise KeyError(
                f"Dataset {data_name} NPZ must contain keys "
                f"{edges_key!r}, {features_key!r}, and {targets_key!r}."
            )
        edges = np.asarray(raw[edges_key], dtype=np.int64)
        features = np.asarray(raw[features_key], dtype=np.float32)
        targets = np.asarray(raw[targets_key])

    if targets.ndim > 1:
        targets = targets.reshape(-1)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(
            f"Dataset {data_name} edges must have shape [num_edges, 2], "
            f"got {edges.shape!r}."
        )
    if features.ndim != 2:
        raise ValueError(
            f"Dataset {data_name} features must have shape "
            f"[num_nodes, num_features], got {features.shape!r}."
        )
    if targets.ndim != 1:
        raise ValueError(
            f"Dataset {data_name} targets must have shape [num_nodes], "
            f"got {targets.shape!r}."
        )
    if features.shape[0] != targets.shape[0]:
        raise ValueError(
            f"Dataset {data_name} has mismatched node counts between "
            f"features ({features.shape[0]}) and targets ({targets.shape[0]})."
        )

    num_nodes = int(features.shape[0])
    if edges.size > 0 and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError(
            f"Dataset {data_name} edge index is out of bounds for {num_nodes} nodes."
        )
    return Data(
        x=torch.from_numpy(features),
        edge_index=torch.from_numpy(edges).long().t().contiguous(),
        y=normalize_node_labels(
            torch.from_numpy(targets).long(),
            num_nodes,
            data_name,
        ),
    )


def _load_local_raw_csv_json(
    data_name: str,
    dataset_config: dict[str, object],
    dataset_dir: str,
) -> Data:
    edge_path = osp.join(dataset_dir, str(dataset_config["edges"]))
    feature_path = osp.join(dataset_dir, str(dataset_config["features"]))
    target_path = osp.join(dataset_dir, str(dataset_config["targets"]))
    target_column = str(dataset_config["target_column"])

    targets: dict[int, str] = {}
    with open(target_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            targets[int(row["id"])] = row[target_column]
    if not targets:
        raise ValueError(f"Dataset {data_name} has no targets in {target_path}")

    num_nodes = max(targets) + 1
    expected_ids = set(range(num_nodes))
    if set(targets) != expected_ids:
        missing_ids = sorted(expected_ids.difference(targets))
        raise ValueError(
            f"Dataset {data_name} is missing target rows for node ids: "
            f"{missing_ids[:10]}"
        )
    labels, class_names = _encode_local_raw_labels(
        [targets[node_id] for node_id in range(num_nodes)],
        data_name,
    )

    with open(feature_path, encoding="utf-8") as handle:
        raw_features = json.load(handle)
    feature_dim = max(
        (int(index) + 1 for indices in raw_features.values() for index in indices),
        default=0,
    )
    features = torch.zeros(
        (num_nodes, feature_dim),
        dtype=torch.float32,
    )
    for raw_node_id, indices in raw_features.items():
        node_id = int(raw_node_id)
        if node_id < 0 or node_id >= num_nodes:
            raise ValueError(
                f"Dataset {data_name} feature node id {node_id} is out "
                f"of bounds for {num_nodes} nodes"
            )
        if indices:
            features[
                node_id,
                torch.tensor(indices, dtype=torch.long),
            ] = 1.0

    edges: list[list[int]] = []
    with open(edge_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if len(columns) < 2:
            raise ValueError(
                f"Dataset {data_name} edge file must have at least two "
                f"columns: {edge_path}"
            )
        source_column, target_column = columns[:2]
        for row in reader:
            source = int(row[source_column])
            target = int(row[target_column])
            if source < 0 or source >= num_nodes or target < 0 or target >= num_nodes:
                raise ValueError(
                    f"Dataset {data_name} edge ({source}, {target}) is "
                    f"out of bounds for {num_nodes} nodes"
                )
            edges.append([source, target])

    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    data = Data(x=features, edge_index=edge_index, y=labels)
    if class_names is not None:
        data.class_names = class_names
    return data


def load_local_raw_dataset_as_pyg(
    data_name: str,
    registry: NodeClsDatasetRegistry,
    dataset_dir: str,
    local_files_only: bool = False,
) -> Data:
    dataset_config = registry.data_sources["local_raw"][data_name]
    if dataset_config.get("distribution") == "local_deezer_npz":
        with open_deezer_file() as stream:
            return _load_local_raw_npz(data_name, dataset_config, stream)
    dataset_dir = str(
        resolve_curated_dataset_dir(
            data_name, dataset_config, dataset_dir, local_files_only=local_files_only,
        )
    )
    if not osp.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory for {data_name} not found. Expected: {dataset_dir}"
        )

    if "npz" in dataset_config:
        with open(osp.join(dataset_dir, str(dataset_config["npz"])), "rb") as stream:
            return _load_local_raw_npz(data_name, dataset_config, stream)
    return _load_local_raw_csv_json(data_name, dataset_config, dataset_dir)


def load_ogb_dataset_as_pyg(
    data_name: str,
    registry: NodeClsDatasetRegistry,
    dataset_dir: str,
    local_files_only: bool = False,
) -> Data:
    from ogb.nodeproppred import PygNodePropPredDataset, dataset_pyg
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    ogb_name = registry.data_sources["ogb"][data_name]
    if local_files_only:
        dir_name = ogb_name.replace("-", "_")
        if osp.exists(osp.join(dataset_dir, f"{dir_name}_pyg")):
            dir_name += "_pyg"
        cache_root = osp.join(dataset_dir, dir_name)
        with open(osp.join(osp.dirname(dataset_pyg.__file__), "master.csv"), newline="") as handle:
            metadata = csv.reader(handle)
            column = next(metadata).index(ogb_name)
            version = next(row[column] for row in metadata if row[0] == "version")
        required = [
            osp.join(cache_root, f"RELEASE_v{version}.txt"),
            osp.join(cache_root, "processed", "geometric_data_processed.pt"),
        ]
        missing = [path for path in required if not osp.isfile(path)]
        if missing:
            raise FileNotFoundError(f"Prepared OGB dataset cache is missing: {missing}")
        PygNodePropPredDataset = prepared_dataset_class(PygNodePropPredDataset)
    cleanup_corrupted_archives(dataset_dir)
    existing_globals = torch.serialization.get_safe_globals()
    graph_types = [Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]
    with torch.serialization.safe_globals([kind for kind in graph_types if kind not in existing_globals]):
        dataset = PygNodePropPredDataset(name=ogb_name, root=dataset_dir)
    data = dataset[0]
    if getattr(data, "y", None) is not None:
        data.y = normalize_node_labels(data.y, data.num_nodes, data_name)

    return data


def load_heterophilous_dataset_pyg(
    data_name: str,
    registry: NodeClsDatasetRegistry,
    dataset_dir: str,
    local_files_only: bool = False,
) -> Data:
    dataset_filename = registry.data_sources["heterophilous"][data_name]
    local_path = osp.join(dataset_dir, f"{dataset_filename}.npz")

    if osp.exists(local_path):
        dataset = np.load(local_path)
    else:
        url = f"https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data/{dataset_filename}.npz"
        dataset = np.load(download_url(url, dataset_dir, local_files_only=local_files_only))

    node_features = torch.tensor(dataset["node_features"])
    labels = normalize_node_labels(torch.tensor(dataset["node_labels"]), len(dataset["node_labels"]), data_name)
    edges = torch.tensor(dataset["edges"], dtype=torch.long)
    data = Data(x=node_features, edge_index=edges.t().contiguous(), y=labels)

    return data


def load_pyg_dataset(
    data_name: str,
    registry: NodeClsDatasetRegistry,
    dataset_dir: str,
    local_files_only: bool = False,
) -> Data:
    dataset_config = registry.data_sources["pyg"][data_name]
    if isinstance(dataset_config, str):
        dataset_class_name = dataset_config
        dataset_params = {}
        root_scope = "dataset"
        unlabeled_values: tuple[int, ...] = ()
    else:
        dataset_class_name = dataset_config["class"]
        root_scope = str(dataset_config.get("root_scope", "dataset")).strip().lower()
        unlabeled_values = tuple(int(value) for value in dataset_config.get("unlabeled_values", ()))
        dataset_params = {
            key: value
            for key, value in dataset_config.items()
            if key not in {"class", "root_scope", "unlabeled_values"}
        }

    dataset_class = getattr(pyg_datasets, dataset_class_name)
    if local_files_only:
        dataset_class = prepared_dataset_class(dataset_class)
    if root_scope == "dataset":
        dataset_root = dataset_dir
    elif root_scope == "source":
        dataset_root = osp.dirname(dataset_dir)
    else:
        raise ValueError(f"Unsupported PyG root_scope={root_scope!r} for dataset {data_name}.")
    os.makedirs(dataset_root, exist_ok=True)

    dataset = dataset_class(root=dataset_root, **dataset_params)
    data = dataset[0]
    if getattr(data, "y", None) is not None:
        if unlabeled_values:
            labels = data.y.clone()
            for value in unlabeled_values:
                labels[labels == value] = -1
            data.y = labels
        data.y = normalize_node_labels(data.y, data.num_nodes, data_name)

    return data
