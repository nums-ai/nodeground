"""NodePFN foundation baseline with preprocessing search.

This adapter uses the official frozen NodePFN inference code and checkpoint,
while letting NodeGround select preprocessing/inference settings by the shared
validation metric policy. No per-dataset gradient training is performed.
"""

from __future__ import annotations

from .settings import (
    NODEPFN_DEFAULTS,
    NODEPFN_HP_SEARCH_SPACE,
    NODEPFN_SETTINGS,
    apply_nodepfn_defaults,
)

from nodeground.integrations.ecoc import generate_ecoc_codebook, aggregate_ecoc_logits

from nodeground.runtime.hparam_search import observed_trial_record

from nodeground.integrations.nodepfn_client import (
    NodePFNTrialResult,
    _nodepfn_device_string,
    _run_nodepfn_trial_subprocess,
    load_nodepfn_classifier_class,
    resolve_nodepfn_checkpoint,
    resolve_nodepfn_source,
)

from nodeground.runtime.seeding import requested_index

from nodeground.models.registry import get_method_spec

import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import SimpleConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

from nodeground.models.interface import FitReport, Model, ModelContext, ModelData, Predictions
from nodeground.runtime.timing_schema import timing_fields
from nodeground.runtime.hparam_search import (
    TrialRecords,
    clone_args_with_overrides,
    sample_search_space,
)
from nodeground.runtime.resources import ResourceMetrics, add_resource_metrics, measure_execution
from nodeground.runtime.seeding import derive_split_seed
from nodeground.training.node_classification.hparams import _get_hp_search_budget
from nodeground.runtime.metrics import (
    _build_metric_payload,
    predict_node_labels_from_logits,
    selection_sort_key,
)
from nodeground.training.node_classification.seeding import (
    _derive_hp_search_seed,
)


NODEPFN_MAX_DIRECT_CLASSES = 20
NODEPFN_ECOC_ALPHABET_SIZE = 20
NODEPFN_ECOC_REDUNDANCY = 4
NODEPFN_ECOC_STRATEGY = "sampled_classes_with_rest_code"
NODEPFN_ECOC_AGGREGATION = "log_likelihood"
NODEPFN_ECOC_ROW_WEIGHTING = "none"
NODEPFN_ECOC_FILTER_REST_TRAIN = False
NODEPFN_LOGIT_FLOOR = -1e9


@dataclass(frozen=True)
class NodePFNPreparedInput:
    x_train: np.ndarray
    y_train: np.ndarray
    x_query: np.ndarray
    train_idx: Tensor
    query_idx: Tensor
    edge_index_run: Tensor


@dataclass(frozen=True)
class NodePFNFittedState:
    prepared: NodePFNPreparedInput
    classifier: Any | None
    ecoc_classifiers: tuple[Any | None, ...]
    ecoc_codebook: np.ndarray | None
    ecoc_train_class_values: np.ndarray
    num_parameters: int


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _valid_indices(mask: Tensor | None, labels: Tensor) -> Tensor:
    labels = labels.view(-1).detach().cpu().long()
    valid = labels >= 0
    if mask is None:
        return valid.nonzero(as_tuple=False).view(-1).long()
    mask = mask.detach().cpu()
    if mask.dtype == torch.bool:
        return (mask.view(-1) & valid).nonzero(as_tuple=False).view(-1).long()
    indices = mask.view(-1).long()
    indices = indices[(indices >= 0) & (indices < int(labels.numel()))]
    return indices[valid[indices]].long()


def _all_query_indices(num_nodes: int, train_idx: Tensor) -> Tensor:
    train_mask = torch.zeros(int(num_nodes), dtype=torch.bool)
    train_mask[train_idx.long()] = True
    return (~train_mask).nonzero(as_tuple=False).view(-1).long()


def remap_nodepfn_edge_index(
    edge_index: Tensor, train_idx: Tensor, query_idx: Tensor, *, num_nodes: int
) -> Tensor:
    old_to_new = torch.full((int(num_nodes),), -1, dtype=torch.long)
    old_to_new[train_idx.long()] = torch.arange(int(train_idx.numel()), dtype=torch.long)
    old_to_new[query_idx.long()] = torch.arange(int(query_idx.numel()), dtype=torch.long) + int(
        train_idx.numel()
    )
    remapped = old_to_new[edge_index.detach().cpu().long()]
    if bool((remapped < 0).any()):
        raise RuntimeError("NodePFN edge remapping encountered an edge outside train/query nodes.")
    return remapped.long()


def _safe_svd_component_count(
    *,
    requested: int,
    num_nodes: int,
    feature_dim: int,
    algorithm: str,
) -> int:
    requested = int(requested)
    algorithm = str(algorithm).strip().lower()
    if algorithm == "arpack":
        return min(requested, int(num_nodes) - 1, int(feature_dim) - 1)
    return min(requested, int(num_nodes) - 1, int(feature_dim))


def build_nodepfn_preprocessed_inputs(
    graph: Data,
    args: Any,
    *,
    labels: Tensor,
    train_mask: Tensor | None,
) -> NodePFNPreparedInput:
    if getattr(graph, "x", None) is None:
        raise RuntimeError("NodePFN requires graph.x node features.")
    if getattr(graph, "edge_index", None) is None:
        raise RuntimeError("NodePFN requires graph.edge_index.")

    x = graph.x.detach().cpu().to(torch.float32)
    num_nodes = int(getattr(graph, "num_nodes", x.size(0)) or x.size(0))
    max_nodes = getattr(args, "nodepfn_max_nodes", NODEPFN_DEFAULTS["nodepfn_max_nodes"])
    if max_nodes is not None and int(max_nodes) > 0 and num_nodes > int(max_nodes):
        raise RuntimeError(
            f"NodePFN attention is quadratic; num_nodes={num_nodes} exceeds nodepfn_max_nodes={int(max_nodes)}."
        )

    train_idx = _valid_indices(train_mask, labels)
    if train_idx.numel() == 0:
        raise RuntimeError("NodePFN requires at least one valid labeled train node.")
    train_classes = torch.unique(
        labels.view(-1).detach().cpu().long().index_select(0, train_idx), sorted=True
    )
    if int(train_classes.numel()) < 2:
        raise RuntimeError("NodePFN requires at least two classes in the valid train context.")

    query_idx = _all_query_indices(num_nodes, train_idx)
    if query_idx.numel() == 0:
        raise RuntimeError("NodePFN requires at least one query node outside the train context.")

    edge_index = graph.edge_index.detach().cpu().long()
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    edge_index, edge_weight = gcn_norm(
        edge_index,
        edge_weight=None,
        num_nodes=num_nodes,
        add_self_loops=True,
    )

    conv = SimpleConv(aggr="sum")
    smoothed = x
    for _ in range(max(0, int(getattr(args, "nodepfn_smoothing_steps", 0)))):
        smoothed = conv(smoothed, edge_index, edge_weight)

    original_feature_dim = int(smoothed.size(1))
    dim_reduction = str(getattr(args, "nodepfn_dim_reduction", "none")).strip().lower()
    svd_algorithm = str(getattr(args, "nodepfn_svd_algorithm", "arpack")).strip().lower()
    effective_n_components: int | None = None
    if dim_reduction == "tsvd":
        effective_n_components = _safe_svd_component_count(
            requested=int(getattr(args, "nodepfn_n_components", 50)),
            num_nodes=int(num_nodes),
            feature_dim=int(original_feature_dim),
            algorithm=svd_algorithm,
        )
        if effective_n_components < 1:
            raise RuntimeError(
                "NodePFN TSVD preprocessing requires at least two nodes and two features "
                "for arpack, or one retained component for randomized SVD."
            )
        reducer = TruncatedSVD(
            n_components=int(effective_n_components),
            algorithm=svd_algorithm,
            random_state=int(getattr(args, "seed", 0)),
        )
        features = reducer.fit_transform(smoothed.numpy()).astype(np.float32, copy=False)
    elif dim_reduction == "none":
        features = smoothed.numpy().astype(np.float32, copy=False)
    else:
        raise RuntimeError(f"Unsupported NodePFN dim reduction {dim_reduction!r}.")

    edge_index_run = remap_nodepfn_edge_index(edge_index, train_idx, query_idx, num_nodes=num_nodes)
    labels_cpu = labels.view(-1).detach().cpu().long()
    return NodePFNPreparedInput(
        x_train=np.asarray(features[train_idx.numpy()], dtype=np.float32),
        y_train=labels_cpu.index_select(0, train_idx).numpy(),
        x_query=np.asarray(features[query_idx.numpy()], dtype=np.float32),
        train_idx=train_idx.long(),
        query_idx=query_idx.long(),
        edge_index_run=edge_index_run,
    )


def nodepfn_effective_hparams(args: Any) -> dict[str, Any]:
    dim_reduction = str(getattr(args, "nodepfn_dim_reduction", "none")).strip().lower()
    hparams: dict[str, Any] = {
        "nodepfn_dim_reduction": dim_reduction,
        "nodepfn_smoothing_steps": int(getattr(args, "nodepfn_smoothing_steps", 0)),
        "nodepfn_n_ensemble": int(getattr(args, "nodepfn_n_ensemble", 32)),
    }
    if dim_reduction == "tsvd":
        hparams["nodepfn_n_components"] = int(getattr(args, "nodepfn_n_components", 50))
        hparams["nodepfn_svd_algorithm"] = (
            str(getattr(args, "nodepfn_svd_algorithm", "arpack")).strip().lower()
        )
    else:
        hparams["nodepfn_n_components"] = None
        hparams["nodepfn_svd_algorithm"] = None
    return hparams


def _hparam_signature(hparams: Mapping[str, Any]) -> str:
    parts = []
    for key, value in sorted(dict(hparams).items()):
        parts.append(f"{key}={value!r}")
    return "|".join(parts)


def _sample_nodepfn_trials(
    args: Any,
    *,
    dataset_name: str,
    split_index: int,
    hp_search_seed: int,
) -> list[dict[str, Any]]:
    search_space = tuple(getattr(args, "hp_search_space", ()) or ())
    if not search_space:
        return []
    search_budget = _get_hp_search_budget(args)
    if search_budget <= 1:
        return []
    seen = {_hparam_signature(nodepfn_effective_hparams(args))}
    sampled_trials: list[dict[str, Any]] = []
    experiment_index = getattr(args, "experiment_index", None)
    attempts = 0
    trial_index = 0
    while len(sampled_trials) < int(search_budget) - 1:
        if attempts >= int(search_budget) * 200:
            break
        if experiment_index is not None:
            trial_seed = int(
                experiment_index.hp_trial_seed(
                    dataset_name=str(dataset_name),
                    resolved_split_index=int(split_index),
                    trial_index=int(trial_index),
                )
            )
        else:
            trial_seed = int(derive_split_seed(int(hp_search_seed), int(trial_index)))
        trial_index += 1
        attempts += 1
        sampled = sample_search_space(search_space, rng=random.Random(trial_seed))
        trial_args = clone_args_with_overrides(args, sampled)
        effective = nodepfn_effective_hparams(trial_args)
        signature = _hparam_signature(effective)
        if signature in seen:
            continue
        seen.add(signature)
        sampled_trials.append(
            {"seed": int(trial_seed), "params": dict(sampled), "hparams": dict(effective)}
        )
    return sampled_trials


def _nodepfn_use_subprocess(args: Any) -> bool:
    return _as_bool(
        getattr(args, "nodepfn_use_subprocess", NODEPFN_DEFAULTS["nodepfn_use_subprocess"])
    )


def _nodepfn_trial_args_dict(args: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"seed": int(getattr(args, "seed", 0))}
    for key in NODEPFN_DEFAULTS:
        if key in {
            "nodepfn_use_subprocess",
            "nodepfn_subprocess_python",
            "nodepfn_subprocess_timeout_sec",
        }:
            continue
        value = getattr(args, key, NODEPFN_DEFAULTS[key])
        if isinstance(value, Path):
            value = str(value)
        payload[key] = value
    return payload


def _instantiate_nodepfn_classifier(
    classifier_cls, args: Any, *, checkpoint_path: Path, device: Any
):
    return classifier_cls(
        device=_nodepfn_device_string(device),
        base_path=str(Path(checkpoint_path).parent),
        N_ensemble_configurations=int(getattr(args, "nodepfn_n_ensemble", 32)),
        seed=int(getattr(args, "seed", 0)),
        batch_size_inference=int(getattr(args, "nodepfn_batch_size_inference", 32)),
        subsample_features=_as_bool(getattr(args, "nodepfn_subsample_features", True)),
        i=0,
        e=int(getattr(args, "nodepfn_epoch", 30)),
    )


def _count_nodepfn_parameters(classifier: Any) -> int:
    explicit = getattr(classifier, "num_parameters", None)
    if explicit is not None:
        return int(explicit)
    model = getattr(classifier, "model", None)
    modules: list[Any] = []
    if isinstance(model, torch.nn.Module):
        modules.append(model)
    elif isinstance(model, (tuple, list)):
        modules.extend(item for item in model if isinstance(item, torch.nn.Module))
    count = 0
    for module in modules:
        count += sum(int(param.numel()) for param in module.parameters())
    return int(count)


def _align_nodepfn_query_logits(classifier: Any, raw: Any, *, num_classes: int) -> Tensor:
    raw_tensor = torch.as_tensor(np.asarray(raw), dtype=torch.float32)
    if raw_tensor.dim() != 2:
        raise RuntimeError(
            f"NodePFN predict_proba returned shape {tuple(raw_tensor.shape)}, expected 2D."
        )
    classes = getattr(classifier, "classes_", None)
    if classes is None:
        classes = np.arange(int(raw_tensor.size(1)))
    classes_array = np.asarray(classes)
    aligned = torch.full(
        (int(raw_tensor.size(0)), int(num_classes)), NODEPFN_LOGIT_FLOOR, dtype=torch.float32
    )
    for col_idx, class_value in enumerate(classes_array.tolist()):
        class_idx = int(class_value)
        if 0 <= class_idx < int(num_classes) and col_idx < int(raw_tensor.size(1)):
            aligned[:, class_idx] = raw_tensor[:, col_idx]
    return aligned


def _predict_nodepfn_query_logits(
    classifier: Any, x_query: np.ndarray, args: Any, *, num_classes: int
) -> Tensor:
    normalize_with_test = _as_bool(getattr(args, "nodepfn_normalize_with_test", True))
    try:
        raw_logits = classifier.predict_proba(
            x_query,
            normalize_with_test=normalize_with_test,
            return_logits=True,
        )
        return _align_nodepfn_query_logits(classifier, raw_logits, num_classes=int(num_classes))
    except TypeError:
        probabilities = classifier.predict_proba(
            x_query,
            normalize_with_test=normalize_with_test,
        )
        prob_tensor = torch.as_tensor(np.asarray(probabilities), dtype=torch.float32).clamp_min(
            1e-12
        )
        return _align_nodepfn_query_logits(
            classifier, torch.log(prob_tensor), num_classes=int(num_classes)
        )


def _align_nodepfn_query_probabilities(classifier: Any, raw: Any, *, alphabet_size: int) -> Tensor:
    raw_tensor = torch.as_tensor(np.asarray(raw), dtype=torch.float32)
    if raw_tensor.dim() != 2:
        raise RuntimeError(
            f"NodePFN predict_proba returned shape {tuple(raw_tensor.shape)}, expected 2D."
        )
    classes = getattr(classifier, "classes_", None)
    if classes is None:
        classes = np.arange(int(raw_tensor.size(1)))
    classes_array = np.asarray(classes)
    aligned = torch.zeros((int(raw_tensor.size(0)), int(alphabet_size)), dtype=torch.float32)
    for col_idx, class_value in enumerate(classes_array.tolist()):
        class_idx = int(class_value)
        if 0 <= class_idx < int(alphabet_size) and col_idx < int(raw_tensor.size(1)):
            aligned[:, class_idx] = raw_tensor[:, col_idx]
    return aligned


def _predict_nodepfn_query_probabilities(
    classifier: Any, x_query: np.ndarray, args: Any, *, alphabet_size: int
) -> Tensor:
    normalize_with_test = _as_bool(getattr(args, "nodepfn_normalize_with_test", True))
    probabilities = classifier.predict_proba(
        x_query,
        normalize_with_test=normalize_with_test,
    )
    return _align_nodepfn_query_probabilities(
        classifier, probabilities, alphabet_size=int(alphabet_size)
    )


def _build_full_nodepfn_logits(
    *,
    labels: Tensor,
    train_idx: Tensor,
    query_idx: Tensor,
    query_logits: Tensor,
    num_classes: int,
) -> Tensor:
    labels_cpu = labels.view(-1).detach().cpu().long()
    logits = torch.full(
        (int(labels_cpu.numel()), int(num_classes)), NODEPFN_LOGIT_FLOOR, dtype=torch.float32
    )
    logits.index_copy_(0, query_idx.long(), query_logits.detach().cpu().to(torch.float32))
    if train_idx.numel() > 0:
        train_logits = torch.full(
            (int(train_idx.numel()), int(num_classes)), -20.0, dtype=torch.float32
        )
        train_labels = labels_cpu.index_select(0, train_idx.long())
        valid = (train_labels >= 0) & (train_labels < int(num_classes))
        if bool(valid.any()):
            row_idx = valid.nonzero(as_tuple=False).view(-1)
            train_logits[row_idx, train_labels[valid]] = 20.0
        logits.index_copy_(0, train_idx.long(), train_logits)
    return logits


def _positions_for_train_labels(y_train: np.ndarray, train_class_values: np.ndarray) -> np.ndarray:
    class_to_pos = {int(value): int(pos) for pos, value in enumerate(train_class_values.tolist())}
    return np.asarray(
        [class_to_pos[int(value)] for value in np.asarray(y_train, dtype=np.int64)], dtype=np.int64
    )


def _fit_nodepfn_state(
    *,
    classifier_cls,
    args: Any,
    graph: Data,
    labels: Tensor,
    train_mask: Tensor | None,
    checkpoint_path: Path,
    device: Any,
    class_count: int,
) -> NodePFNFittedState:
    prepared = build_nodepfn_preprocessed_inputs(graph, args, labels=labels, train_mask=train_mask)
    many_class_enabled = int(class_count) > NODEPFN_MAX_DIRECT_CLASSES
    train_class_values = np.unique(np.asarray(prepared.y_train, dtype=np.int64)).astype(
        np.int64, copy=False
    )
    if not many_class_enabled:
        if int(train_class_values.size) > NODEPFN_MAX_DIRECT_CLASSES:
            raise RuntimeError(
                f"NodePFN supports at most {NODEPFN_MAX_DIRECT_CLASSES} train-context classes, "
                f"got {int(train_class_values.size)}."
            )
        classifier = _instantiate_nodepfn_classifier(
            classifier_cls,
            args,
            checkpoint_path=checkpoint_path,
            device=device,
        )
        classifier.fit(
            prepared.x_train, prepared.y_train, prepared.edge_index_run, overwrite_warning=True
        )
        return NodePFNFittedState(
            prepared=prepared,
            classifier=classifier,
            ecoc_classifiers=(),
            ecoc_codebook=None,
            ecoc_train_class_values=train_class_values,
            num_parameters=int(_count_nodepfn_parameters(classifier)),
        )

    codebook = generate_ecoc_codebook(
        int(train_class_values.size),
        seed=int(getattr(args, "seed", 0)),
        alphabet_size=NODEPFN_ECOC_ALPHABET_SIZE,
        redundancy=NODEPFN_ECOC_REDUNDANCY,
    )
    train_label_positions = _positions_for_train_labels(prepared.y_train, train_class_values)
    classifiers: list[Any | None] = []
    num_parameters = 0
    for row_codes_by_class in codebook:
        row_train_codes = np.asarray(row_codes_by_class, dtype=np.int64)[train_label_positions]
        if np.unique(row_train_codes).size < 2:
            classifiers.append(None)
            continue
        classifier = _instantiate_nodepfn_classifier(
            classifier_cls,
            args,
            checkpoint_path=checkpoint_path,
            device=device,
        )
        classifier.fit(
            prepared.x_train, row_train_codes, prepared.edge_index_run, overwrite_warning=True
        )
        if num_parameters <= 0:
            num_parameters = int(_count_nodepfn_parameters(classifier))
        classifiers.append(classifier)
    return NodePFNFittedState(
        prepared=prepared,
        classifier=None,
        ecoc_classifiers=tuple(classifiers),
        ecoc_codebook=codebook,
        ecoc_train_class_values=train_class_values,
        num_parameters=int(num_parameters),
    )


def _predict_nodepfn_prepared(
    *,
    prepared: NodePFNPreparedInput,
    classifier: Any,
    args: Any,
    labels: Tensor,
    num_classes: int,
) -> tuple[Tensor, Tensor]:
    query_logits = _predict_nodepfn_query_logits(
        classifier,
        prepared.x_query,
        args,
        num_classes=int(num_classes),
    )
    logits = _build_full_nodepfn_logits(
        labels=labels,
        train_idx=prepared.train_idx,
        query_idx=prepared.query_idx,
        query_logits=query_logits,
        num_classes=int(num_classes),
    )
    predictions = predict_node_labels_from_logits(logits).detach().cpu().long()
    return predictions, logits.detach().cpu()


def _predict_nodepfn_state(
    *,
    fitted: NodePFNFittedState,
    args: Any,
    labels: Tensor,
    num_classes: int,
) -> tuple[Tensor, Tensor]:
    prepared = fitted.prepared
    if fitted.ecoc_codebook is None:
        if fitted.classifier is None:
            raise RuntimeError("NodePFN direct state is missing its classifier.")
        return _predict_nodepfn_prepared(
            prepared=prepared,
            classifier=fitted.classifier,
            args=args,
            labels=labels,
            num_classes=int(num_classes),
        )

    row_probabilities: list[np.ndarray] = []
    query_count = int(prepared.x_query.shape[0])
    for classifier in fitted.ecoc_classifiers:
        if classifier is None:
            row_probabilities.append(
                np.full(
                    (query_count, NODEPFN_ECOC_ALPHABET_SIZE),
                    1.0 / float(NODEPFN_ECOC_ALPHABET_SIZE),
                    dtype=np.float32,
                )
            )
            continue
        row_prob = _predict_nodepfn_query_probabilities(
            classifier,
            prepared.x_query,
            args,
            alphabet_size=NODEPFN_ECOC_ALPHABET_SIZE,
        )
        row_probabilities.append(row_prob.detach().cpu().numpy().astype(np.float32, copy=False))
    if not row_probabilities:
        raise RuntimeError("NodePFN ECOC state has no row probability sources.")
    train_class_logits = torch.from_numpy(
        aggregate_ecoc_logits(
            np.stack(row_probabilities, axis=0),
            fitted.ecoc_codebook,
            alphabet_size=NODEPFN_ECOC_ALPHABET_SIZE,
            mask_rest=True,
        )
    )
    query_logits = torch.full(
        (query_count, int(num_classes)), NODEPFN_LOGIT_FLOOR, dtype=torch.float32
    )
    for local_idx, class_value in enumerate(fitted.ecoc_train_class_values.tolist()):
        class_idx = int(class_value)
        if 0 <= class_idx < int(num_classes):
            query_logits[:, class_idx] = train_class_logits[:, int(local_idx)]
    logits = _build_full_nodepfn_logits(
        labels=labels,
        train_idx=prepared.train_idx,
        query_idx=prepared.query_idx,
        query_logits=query_logits,
        num_classes=int(num_classes),
    )
    predictions = predict_node_labels_from_logits(logits).detach().cpu().long()
    return predictions, logits.detach().cpu()


def _build_trial_summary(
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


def _build_skipped_trial_record(
    *, trial_id: int, hparams: Mapping[str, Any], failure_reason: str, seed: int | None = None
) -> dict[str, Any]:
    return {
        "seed": seed,
        "trial_id": int(trial_id),
        "status": "skipped",
        "hparams": dict(hparams),
        "failure_reason": str(failure_reason).strip()[:1000],
    }


class NodePFNMethod(Model):
    settings = NODEPFN_SETTINGS
    display_name = get_method_spec("nodepfn").display_name
    method_family = get_method_spec("nodepfn").family
    supported_families = ("graph",)
    input_structure = "graph"

    def __init__(self, args) -> None:
        self.args = apply_nodepfn_defaults(args)
        self.method_name = "nodepfn"

    def _selection_key(self, metric_payload: Mapping[str, Any]) -> tuple[float, float]:
        return selection_sort_key(dict(metric_payload), split="val", tie_break_split="train")

    def _run_trial(
        self,
        *,
        trial_args: Any,
        graph: Data,
        labels: Tensor,
        train_mask: Tensor | None,
        num_classes: int,
        class_count: int,
        classifier_cls,
        checkpoint_path: Path,
        device: Any,
        source_root: Path | None = None,
    ) -> tuple[NodePFNTrialResult, ResourceMetrics, ResourceMetrics]:
        if _nodepfn_use_subprocess(trial_args):
            if source_root is None:
                raise RuntimeError("NodePFN subprocess execution requires source_root.")
            return _run_nodepfn_trial_subprocess(
                args=trial_args,
                graph=graph,
                labels=labels,
                train_mask=train_mask,
                num_classes=int(num_classes),
                class_count=int(class_count),
                source_root=Path(source_root),
                checkpoint_path=Path(checkpoint_path),
                device=device,
                trial_configuration=_nodepfn_trial_args_dict,
                effective_hparams=nodepfn_effective_hparams,
            )

        fitted, train_resource = measure_execution(
            lambda: _fit_nodepfn_state(
                classifier_cls=classifier_cls,
                args=trial_args,
                graph=graph,
                labels=labels,
                train_mask=train_mask,
                checkpoint_path=checkpoint_path,
                device=device,
                class_count=int(class_count),
            ),
            device=device,
        )
        prediction_pack, inference_resource = measure_execution(
            lambda: _predict_nodepfn_state(
                fitted=fitted,
                args=trial_args,
                labels=labels,
                num_classes=int(num_classes),
            ),
            device=device,
        )
        predictions, logits = prediction_pack
        hparams = nodepfn_effective_hparams(trial_args)
        return (
            NodePFNTrialResult(
                predictions=predictions,
                logits=logits,
                num_parameters=int(fitted.num_parameters),
                hparams=dict(hparams),
            ),
            train_resource,
            inference_resource,
        )

    def fit(self, data: ModelData, context: ModelContext) -> FitReport:
        if str(context.dataset_spec.family) != "graph":
            raise ValueError("NodePFN currently supports graph datasets only.")
        split_index = requested_index(context.args)
        hp_search_seed = _derive_hp_search_seed(
            context.args, context.dataset_spec.name, split_index
        )
        print(f"\n=== Evaluating Dataset: {context.dataset_spec.name} ===")
        print(f"[NodePFN] Split index: {split_index}")
        print(
            "[NodePFN] Frozen checkpoint inference with preprocessing HP search; no gradient training."
        )

        graph = data.graph
        if getattr(graph, "x", None) is None:
            raise RuntimeError("NodePFN requires graph.x node features.")
        if getattr(graph, "edge_index", None) is None:
            raise RuntimeError("NodePFN requires graph.edge_index.")
        graph.x = graph.x.to(torch.float32)
        graph = graph.cpu()
        labels = graph.y.view(-1).detach().cpu().long()
        task_type = context.task_type
        num_classes = data.num_classes
        if num_classes < 2:
            raise RuntimeError(f"NodePFN supports at least two valid classes, got {num_classes}.")
        class_count = num_classes

        source_root = resolve_nodepfn_source(self.args)
        checkpoint_path = resolve_nodepfn_checkpoint(self.args)
        classifier_cls = (
            None
            if _nodepfn_use_subprocess(self.args)
            else load_nodepfn_classifier_class(source_root)
        )

        trial_records = TrialRecords(context.args)
        skipped_trials = 0
        successful_trials = 0
        total_train_resource = ResourceMetrics()
        total_inference_resource = ResourceMetrics()

        best_metric_payload: dict[str, Any] | None = None
        best_summary: dict[str, Any] | None = None
        selected_args = self.args
        selected_trial_id = 1

        default_result, default_train_resource, default_inference_resource = self._run_trial(
            trial_args=self.args,
            graph=graph,
            labels=labels,
            train_mask=getattr(graph, "train_mask", None),
            num_classes=int(num_classes),
            class_count=int(class_count),
            classifier_cls=classifier_cls,
            checkpoint_path=checkpoint_path,
            device=context.device,
            source_root=source_root,
        )
        default_metric_payload = context._evaluate_candidate(
            default_result.predictions,
            logits=default_result.logits,
            task_type=task_type,
        )
        default_summary = _build_trial_summary(
            metric_payload=default_metric_payload,
            train_resource=default_train_resource,
            inference_resource=default_inference_resource,
            num_parameters=default_result.num_parameters,
            hparams=default_result.hparams,
        )
        trial_records.append(
            observed_trial_record(
                trial_id=1,
                metric_payload=default_metric_payload,
                hparams=default_result.hparams,
                seed=int(self.args.seed),
            )
        )
        successful_trials += 1
        total_train_resource = add_resource_metrics(total_train_resource, default_train_resource)
        total_inference_resource = add_resource_metrics(
            total_inference_resource, default_inference_resource
        )
        best_metric_payload = dict(default_metric_payload)
        best_summary = dict(default_summary)

        sampled_trials = _sample_nodepfn_trials(
            self.args,
            dataset_name=str(context.dataset_spec.name),
            split_index=int(split_index),
            hp_search_seed=int(hp_search_seed),
        )
        if sampled_trials:
            print(
                f"[NodePFN] Running {len(sampled_trials)} preprocessing trials "
                f"with seed {hp_search_seed}."
            )
        for offset, sampled in enumerate(sampled_trials, start=2):
            trial_args = clone_args_with_overrides(self.args, sampled["params"])
            trial_args.seed = int(sampled["seed"])
            try:
                trial_result, train_resource, inference_resource = self._run_trial(
                    trial_args=trial_args,
                    graph=graph,
                    labels=labels,
                    train_mask=getattr(graph, "train_mask", None),
                    num_classes=int(num_classes),
                    class_count=int(class_count),
                    classifier_cls=classifier_cls,
                    checkpoint_path=checkpoint_path,
                    device=context.device,
                    source_root=source_root,
                )
                metric_payload = context._evaluate_candidate(
                    trial_result.predictions,
                    logits=trial_result.logits,
                    task_type=task_type,
                )
                summary = _build_trial_summary(
                    metric_payload=metric_payload,
                    train_resource=train_resource,
                    inference_resource=inference_resource,
                    num_parameters=trial_result.num_parameters,
                    hparams=trial_result.hparams,
                )
                trial_records.append(
                    observed_trial_record(
                        trial_id=int(offset),
                        metric_payload=metric_payload,
                        hparams=trial_result.hparams,
                        seed=int(trial_args.seed),
                    )
                )
                successful_trials += 1
                total_train_resource = add_resource_metrics(total_train_resource, train_resource)
                total_inference_resource = add_resource_metrics(
                    total_inference_resource, inference_resource
                )
                if self._selection_key(metric_payload) > self._selection_key(best_metric_payload):
                    best_metric_payload = dict(metric_payload)
                    best_summary = dict(summary)
                    selected_args = trial_args
                    selected_trial_id = int(offset)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:  # noqa: BLE001
                skipped_trials += 1
                trial_records.append(
                    _build_skipped_trial_record(
                        trial_id=int(offset),
                        hparams=dict(sampled["hparams"]),
                        failure_reason=f"{type(exc).__name__}: {exc}",
                        seed=int(trial_args.seed),
                    )
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        assert best_summary is not None
        summary = {
            "default": dict(default_summary),
            "hp_tuned": {
                "selected": dict(best_summary),
                "search": {
                    "fit_stage_gpu_peak_allocated_bytes": max(
                        int(total_train_resource.gpu_peak_allocated_bytes),
                        int(total_inference_resource.gpu_peak_allocated_bytes),
                    ),
                    "completed_trials": len(trial_records),
                    "successful_trials": int(successful_trials),
                    "skipped_trials": int(skipped_trials),
                },
                "selected_trial_id": int(selected_trial_id),
                "trials": list(trial_records),
            },
        }
        self._fit_state = {
            "graph": graph,
            "selected_args": selected_args,
            "source_root": Path(source_root),
            "checkpoint_path": str(checkpoint_path),
            "num_classes": int(num_classes),
            "class_count": int(class_count),
        }
        return FitReport.from_summary(
            summary,
        )

    def predict(
        self,
        data: ModelData,
        context: ModelContext,
    ) -> Predictions:
        del data
        graph = self._fit_state.get("graph")
        selected_args = self._fit_state.get("selected_args")
        source_root = self._fit_state.get("source_root")
        checkpoint_path = self._fit_state.get("checkpoint_path")
        labels = getattr(graph, "y", None)
        if not isinstance(graph, Data):
            raise RuntimeError("NodePFN fit did not retain a prediction graph.")
        if selected_args is None:
            raise RuntimeError("NodePFN fit did not retain selected preprocessing arguments.")
        if source_root is None or checkpoint_path is None:
            raise RuntimeError("NodePFN fit did not retain source/checkpoint paths.")
        if labels is None:
            raise RuntimeError("NodePFN fit did not retain evaluation labels.")

        num_classes = int(self._fit_state.get("num_classes", context.num_classes))
        class_count = int(self._fit_state.get("class_count", context.num_classes))
        if _nodepfn_use_subprocess(selected_args):
            result, _train_resource, _inference_resource = _run_nodepfn_trial_subprocess(
                args=selected_args,
                trial_configuration=_nodepfn_trial_args_dict,
                effective_hparams=nodepfn_effective_hparams,
                graph=graph,
                labels=labels,
                train_mask=getattr(graph, "train_mask", None),
                num_classes=int(num_classes),
                class_count=int(class_count),
                source_root=Path(source_root),
                checkpoint_path=Path(checkpoint_path),
                device=context.device,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return Predictions(
                logits=result.logits.detach().cpu().clone(),
                predictions=result.predictions.detach().cpu().long(),
                num_parameters=int(result.num_parameters),
                metadata={
                    "inference_gpu_peak_allocated_bytes": int(
                        _inference_resource.gpu_peak_allocated_bytes
                    )
                },
            )

        classifier_cls = load_nodepfn_classifier_class(Path(source_root))
        fitted = _fit_nodepfn_state(
            classifier_cls=classifier_cls,
            args=selected_args,
            graph=graph,
            labels=labels,
            train_mask=getattr(graph, "train_mask", None),
            checkpoint_path=Path(checkpoint_path),
            device=context.device,
            class_count=int(class_count),
        )
        predictions, logits = _predict_nodepfn_state(
            fitted=fitted,
            args=selected_args,
            labels=labels,
            num_classes=int(num_classes),
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Predictions(
            logits=logits.detach().cpu().clone(),
            predictions=predictions.detach().cpu().long(),
            num_parameters=int(fitted.num_parameters),
        )


__all__ = [
    "NODEPFN_DEFAULTS",
    "NODEPFN_ECOC_ALPHABET_SIZE",
    "NODEPFN_ECOC_REDUNDANCY",
    "NODEPFN_ECOC_STRATEGY",
    "NODEPFN_HP_SEARCH_SPACE",
    "NODEPFN_MAX_DIRECT_CLASSES",
    "NodePFNMethod",
    "apply_nodepfn_defaults",
    "build_nodepfn_preprocessed_inputs",
    "nodepfn_effective_hparams",
    "remap_nodepfn_edge_index",
]
