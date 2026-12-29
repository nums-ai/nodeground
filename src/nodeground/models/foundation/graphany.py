"""GraphAny foundation-model baselines.

This is a native PyTorch/PyG adaptation of the official GraphAny inference
path: LinearGNN channel logits are solved analytically from target train labels,
then a frozen pretrained GraphAny MLP fuses the channel predictions.
"""

from __future__ import annotations

from .settings import (
    GRAPHANY_VARIANTS,
    GRAPHANY_DEFAULTS,
    GRAPHANY_SETTINGS,
    apply_graphany_defaults,
)

from nodeground.integrity import sha256

from nodeground.runtime.types import count_model_parameters
from nodeground.runtime.seeding import requested_index

from nodeground.models.registry import get_method_spec

import math
import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

from nodeground.models.interface import FitReport, Model, ModelContext, ModelData, Predictions
from nodeground.models.foundation.checkpoint_cache import (
    foundation_checkpoint_cache_dir,
    local_foundation_checkpoint_path,
    require_download_allowed,
)
from nodeground.runtime.resources import measure_execution
from nodeground.runtime.hparam_search import observed_trial_record
from nodeground.runtime.metrics import (
    predict_node_labels_from_logits,
)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _unique_edges(edge_index: Tensor, *, num_nodes: int) -> Tensor:
    if edge_index.numel() == 0:
        return edge_index.reshape(2, 0)
    flat = edge_index[0].to(torch.long) * int(num_nodes) + edge_index[1].to(torch.long)
    unique_flat = torch.unique(flat, sorted=True)
    return torch.stack((unique_flat // int(num_nodes), unique_flat % int(num_nodes)), dim=0)


def prepare_graphany_edge_index(
    edge_index: Tensor,
    *,
    num_nodes: int,
    add_self_loop: bool,
    to_bidirected: bool,
) -> Tensor:
    edge_index = edge_index.detach().cpu().long()
    if bool(add_self_loop):
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=int(num_nodes))
    else:
        edge_index, _ = remove_self_loops(edge_index)
    if bool(to_bidirected):
        edge_index = to_undirected(edge_index, num_nodes=int(num_nodes))
    return _unique_edges(edge_index, num_nodes=int(num_nodes))


def mean_aggregate(edge_index: Tensor, x: Tensor, *, num_nodes: int) -> Tensor:
    out = torch.zeros((int(num_nodes), int(x.size(1))), dtype=x.dtype, device=x.device)
    if edge_index.numel() == 0:
        return out
    src = edge_index[0].to(device=x.device, dtype=torch.long)
    dst = edge_index[1].to(device=x.device, dtype=torch.long)
    messages = x.index_select(0, src)
    out.index_add_(0, dst, messages)
    degree = torch.zeros((int(num_nodes),), dtype=x.dtype, device=x.device)
    degree.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
    return out / degree.clamp_min(1.0).view(-1, 1)


def build_graphany_feature_channels(
    graph: Data,
    *,
    n_hops: int = 2,
    add_self_loop: bool = False,
    to_bidirected: bool = True,
) -> dict[str, Tensor]:
    if getattr(graph, "x", None) is None:
        raise RuntimeError("GraphAny requires graph.x node features.")
    if getattr(graph, "edge_index", None) is None:
        raise RuntimeError("GraphAny requires graph.edge_index.")
    x = graph.x.detach().cpu().to(torch.float32)
    num_nodes = int(getattr(graph, "num_nodes", x.size(0)) or x.size(0))
    n_hops = int(n_hops)
    if n_hops < 0:
        raise ValueError("graphany_n_hops must be >= 0.")
    edge_index = prepare_graphany_edge_index(
        graph.edge_index,
        num_nodes=num_nodes,
        add_self_loop=bool(add_self_loop),
        to_bidirected=bool(to_bidirected),
    )

    features: dict[str, Tensor] = {"X": x}
    low_pass = x
    high_pass = x
    for hop_idx in range(1, n_hops + 1):
        low_pass = mean_aggregate(edge_index, low_pass, num_nodes=num_nodes)
        high_pass = high_pass - mean_aggregate(edge_index, high_pass, num_nodes=num_nodes)
        features[f"L{hop_idx}"] = low_pass
        features[f"H{hop_idx}"] = high_pass
    return features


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


def infer_num_classes(labels: Tensor) -> int:
    valid_labels = labels.view(-1).detach().cpu().long()
    valid_labels = valid_labels[valid_labels >= 0]
    if valid_labels.numel() == 0:
        raise RuntimeError("GraphAny cannot infer classes without valid labels.")
    return int(valid_labels.max().item()) + 1


def compute_linear_gnn_logits(
    features: Mapping[str, Tensor],
    labels: Tensor,
    train_mask: Tensor | None,
    *,
    num_classes: int | None = None,
    channels: Sequence[str] | None = None,
) -> dict[str, Tensor]:
    labels_cpu = labels.view(-1).detach().cpu().long()
    ref_nodes = _valid_indices(train_mask, labels_cpu)
    if ref_nodes.numel() == 0:
        raise RuntimeError(
            "GraphAny requires at least one valid labeled train node for analytical inference."
        )
    if num_classes is None:
        num_classes = infer_num_classes(labels_cpu)
    requested_channels = tuple(channels or tuple(features.keys()))
    logits: dict[str, Tensor] = {}
    y_ref = F.one_hot(labels_cpu.index_select(0, ref_nodes), int(num_classes)).to(torch.float32)
    for channel in requested_channels:
        if channel not in features:
            raise RuntimeError(f"GraphAny channel {channel!r} is unavailable.")
        channel_features = features[channel].detach().cpu().to(torch.float32)
        solution = torch.linalg.lstsq(
            channel_features.index_select(0, ref_nodes),
            y_ref,
            driver="gelss",
        ).solution
        logits[channel] = channel_features @ solution
    return logits


def _conditional_gaussian_prob_rows(
    distances: Tensor, self_columns: Tensor, *, entropy: float
) -> Tensor:
    num_rows, num_items = int(distances.size(0)), int(distances.size(1))
    if num_items <= 1:
        return torch.zeros_like(distances)
    target_entropy = math.log(float(2.0 ** float(entropy)))
    row_ids = torch.arange(num_rows, device=distances.device)
    valid_mask = torch.ones((num_rows, num_items), dtype=torch.bool, device=distances.device)
    valid_mask[row_ids, self_columns.to(device=distances.device, dtype=torch.long)] = False
    valid_float = valid_mask.to(distances.dtype)
    valid_count = valid_float.sum(dim=1, keepdim=True).clamp_min(1.0)
    masked_distances = distances.to(torch.float32)
    masked_distances = masked_distances.masked_fill(~valid_mask, 0.0)

    beta = torch.ones((num_rows,), dtype=torch.float32, device=distances.device)
    beta_min = torch.full_like(beta, -float("inf"))
    beta_max = torch.full_like(beta, float("inf"))
    normalized = valid_float / valid_count
    for _ in range(50):
        p = torch.exp(-masked_distances * beta.view(-1, 1)) * valid_float
        sum_p = p.sum(dim=1, keepdim=True)
        underflow = (~torch.isfinite(sum_p)) | (sum_p <= 1e-12)
        normalized = p / sum_p.clamp_min(1e-12)
        normalized = torch.where(underflow, valid_float / valid_count, normalized)
        entropy_value = torch.log(sum_p.view(-1).clamp_min(1e-12)) + beta * (
            masked_distances * normalized
        ).sum(dim=1)
        entropy_value = torch.where(
            underflow.view(-1),
            torch.full_like(entropy_value, float(target_entropy)),
            entropy_value,
        )
        diff = entropy_value - float(target_entropy)
        active = torch.abs(diff) > 1e-5
        if not bool(active.any()):
            break
        increase_beta = active & (diff > 0)
        decrease_beta = active & (diff <= 0)
        if bool(increase_beta.any()):
            beta_min[increase_beta] = beta[increase_beta]
            beta[increase_beta] = torch.where(
                torch.isfinite(beta_max[increase_beta]),
                (beta[increase_beta] + beta_max[increase_beta]) / 2.0,
                beta[increase_beta] * 2.0,
            )
        if bool(decrease_beta.any()):
            beta_max[decrease_beta] = beta[decrease_beta]
            beta[decrease_beta] = torch.where(
                torch.isfinite(beta_min[decrease_beta]),
                (beta[decrease_beta] + beta_min[decrease_beta]) / 2.0,
                beta[decrease_beta] / 2.0,
            )
    return normalized


def compute_graphany_distance_features(
    channel_logits: Mapping[str, Tensor],
    *,
    feat_channels: Sequence[str],
    entropy: float,
    batch_size: int = 100000,
) -> Tensor:
    stacked = torch.stack(
        [channel_logits[channel].detach().cpu().to(torch.float32) for channel in feat_channels],
        dim=1,
    )
    num_nodes, num_channels, _num_classes = stacked.shape
    dist_feat_dim = int(num_channels) * (int(num_channels) - 1)
    if dist_feat_dim <= 0:
        return torch.zeros((int(num_nodes), 0), dtype=torch.float32)
    pair_mask = ~torch.eye(int(num_channels), dtype=torch.bool).view(-1)
    batch_size = max(1, int(batch_size))
    chunks: list[Tensor] = []
    for start in range(0, int(num_nodes), batch_size):
        stop = min(start + batch_size, int(num_nodes))
        values = stacked[start:stop]
        diff = values[:, :, None, :] - values[:, None, :, :]
        distances = torch.sum(diff * diff, dim=-1).to(torch.float32)
        rows = distances.reshape(-1, int(num_channels))
        self_columns = torch.arange(int(num_channels), dtype=torch.long).repeat(int(stop - start))
        probabilities = _conditional_gaussian_prob_rows(
            rows,
            self_columns,
            entropy=float(entropy),
        ).reshape(int(stop - start), int(num_channels), int(num_channels))
        chunks.append(
            probabilities.reshape(int(stop - start), int(num_channels) * int(num_channels))[
                :, pair_mask
            ]
        )
    if not chunks:
        return torch.zeros((0, dist_feat_dim), dtype=torch.float32)
    return torch.cat(chunks, dim=0).to(torch.float32)


class GraphAnyMLP(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        n_layers: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        if int(n_layers) == 1:
            self.lins.append(nn.Linear(int(in_channels), int(out_channels)))
            self.bns.append(nn.BatchNorm1d(int(out_channels)))
        else:
            self.lins.append(nn.Linear(int(in_channels), int(hidden_channels)))
            self.bns.append(nn.BatchNorm1d(int(hidden_channels)))
            for _ in range(int(n_layers) - 2):
                self.lins.append(nn.Linear(int(hidden_channels), int(hidden_channels)))
                self.bns.append(nn.BatchNorm1d(int(hidden_channels)))
            self.lins.append(nn.Linear(int(hidden_channels), int(out_channels)))
        self.dropout = float(dropout)

    def forward(self, x: Tensor) -> Tensor:
        for layer_idx, linear in enumerate(self.lins[:-1]):
            x = F.relu(linear(x), inplace=True)
            if int(x.shape[0]) > 1:
                x = self.bns[layer_idx](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lins[-1](x)


class GraphAnyFusion(nn.Module):
    def __init__(
        self,
        *,
        feat_channels: Sequence[str],
        pred_channels: Sequence[str],
        entropy: float,
        att_temperature: float,
        n_hidden: int,
        n_mlp_layer: int,
    ) -> None:
        super().__init__()
        self.feat_channels = tuple(feat_channels)
        self.pred_channels = tuple(pred_channels)
        self.entropy = float(entropy)
        self.att_temperature = float(att_temperature)
        dist_feat_dim = len(self.feat_channels) * (len(self.feat_channels) - 1)
        self.mlp = GraphAnyMLP(
            dist_feat_dim, int(n_hidden), len(self.pred_channels), int(n_mlp_layer)
        )

    def forward(
        self, logit_dict: Mapping[str, Tensor], dist: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        y_pred = torch.stack([logit_dict[channel] for channel in self.pred_channels], dim=1)
        if dist is None:
            dist = compute_graphany_distance_features(
                logit_dict,
                feat_channels=self.feat_channels,
                entropy=self.entropy,
            ).to(y_pred.device)
        attention = self.mlp(dist)
        attention = torch.softmax(attention / self.att_temperature, dim=-1)
        fused = torch.sum(attention.unsqueeze(-1) * y_pred, dim=1)
        return fused, attention


def _strip_graphany_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    stripped: dict[str, Tensor] = {}
    for key, value in dict(state_dict).items():
        key = key.removeprefix("gnn_model.")
        stripped[key] = value
    return stripped


def infer_graphany_model_config_from_state_dict(
    state_dict: Mapping[str, Tensor],
    *,
    feat_channels: Sequence[str],
    pred_channels: Sequence[str],
    entropy: float,
    att_temperature: float,
) -> dict[str, Any]:
    stripped = _strip_graphany_state_dict(state_dict)
    linear_weights = sorted(
        (
            (int(key.split(".")[2]), value)
            for key, value in stripped.items()
            if key.startswith("mlp.lins.") and key.endswith(".weight")
        ),
        key=lambda item: item[0],
    )
    if not linear_weights:
        raise RuntimeError("GraphAny checkpoint does not contain MLP linear weights.")
    n_mlp_layer = len(linear_weights)
    first_weight = linear_weights[0][1]
    last_weight = linear_weights[-1][1]
    expected_in = len(tuple(feat_channels)) * (len(tuple(feat_channels)) - 1)
    expected_out = len(tuple(pred_channels))
    if int(first_weight.shape[1]) != int(expected_in):
        raise RuntimeError(
            f"GraphAny checkpoint input dim {int(first_weight.shape[1])} does not match expected {expected_in}."
        )
    if int(last_weight.shape[0]) != int(expected_out):
        raise RuntimeError(
            f"GraphAny checkpoint output dim {int(last_weight.shape[0])} does not match expected {expected_out}."
        )
    n_hidden = int(first_weight.shape[0]) if n_mlp_layer > 1 else int(last_weight.shape[0])
    return {
        "feat_channels": tuple(feat_channels),
        "pred_channels": tuple(pred_channels),
        "entropy": float(entropy),
        "att_temperature": float(att_temperature),
        "n_hidden": int(n_hidden),
        "n_mlp_layer": int(n_mlp_layer),
    }


def build_graphany_fusion_from_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    feat_channels: Sequence[str],
    pred_channels: Sequence[str],
    entropy: float,
    att_temperature: float,
) -> GraphAnyFusion:
    raw_state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(raw_state, Mapping):
        raise RuntimeError("GraphAny checkpoint must contain a state_dict mapping.")
    model_config = infer_graphany_model_config_from_state_dict(
        raw_state,
        feat_channels=feat_channels,
        pred_channels=pred_channels,
        entropy=float(entropy),
        att_temperature=float(att_temperature),
    )
    model = GraphAnyFusion(**model_config)
    model.load_state_dict(_strip_graphany_state_dict(raw_state), strict=True)
    model.eval()
    return model


def graphany_cache_dir() -> Path:
    return foundation_checkpoint_cache_dir("graphany")


def _verify_graphany_checkpoint(path: Path, expected_sha256: str) -> None:
    actual_sha256 = sha256(path)
    if actual_sha256.lower() != str(expected_sha256).lower():
        raise RuntimeError(
            f"GraphAny checkpoint SHA256 mismatch for {path}: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )


def _download_graphany_checkpoint(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            tmp_path.write_bytes(response.read())
        _verify_graphany_checkpoint(tmp_path, expected_sha256)
        tmp_path.replace(destination)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_graphany_checkpoint(args: Any) -> Path:
    variant = str(getattr(args, "graphany_variant", "arxiv")).strip().lower()
    spec = GRAPHANY_VARIANTS[variant]
    expected_sha256 = str(getattr(args, "graphany_checkpoint_sha256", None) or spec["sha256"])
    explicit_path = getattr(args, "graphany_checkpoint_path", None)
    if explicit_path:
        path = Path(explicit_path)
        _verify_graphany_checkpoint(path, expected_sha256)
        return path
    local_path = local_foundation_checkpoint_path("graphany", str(spec["file_name"]), args=args)
    if local_path is not None:
        _verify_graphany_checkpoint(local_path, expected_sha256)
        return local_path
    cache_dir = Path(getattr(args, "graphany_checkpoint_cache_dir", graphany_cache_dir()))
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache_dir / str(spec["file_name"])
    if checkpoint_path.exists():
        actual_sha256 = sha256(checkpoint_path)
        if actual_sha256.lower() == expected_sha256.lower():
            return checkpoint_path
    require_download_allowed(args, checkpoint_path)
    _download_graphany_checkpoint(
        str(spec["url"]),
        checkpoint_path,
        expected_sha256,
    )
    return checkpoint_path


def _load_checkpoint(path: Path) -> dict[str, Any]:
    # The pinned upstream files contain OmegaConf objects that PyTorch's
    # weights-only unpickler cannot decode. Their bytes are verified first.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"GraphAny checkpoint at {path} did not load as a dictionary.")
    return checkpoint


def _build_graphany_summary(*, num_parameters: int, task_type: str) -> dict[str, Any]:
    block = {
        "num_parameters": int(num_parameters),
        "task_type": str(task_type),
    }
    return {
        "default": dict(block),
        "hp_tuned": {
            "selected": dict(block),
            "search": {
                "completed_trials": 1,
                "successful_trials": 1,
                "skipped_trials": 0,
            },
            "selected_trial_id": 1,
            "trials": [],
        },
    }


class GraphAnyMethod(Model):
    settings = GRAPHANY_SETTINGS
    display_name = get_method_spec("graphany_arxiv").display_name
    method_family = get_method_spec("graphany_arxiv").family
    supported_families = ("graph",)
    input_structure = "graph"

    def __init__(self, args) -> None:
        self.args = apply_graphany_defaults(args)
        self.variant = str(self.args.graphany_variant)
        self.method_name = str(GRAPHANY_VARIANTS[self.variant]["canonical"])

    def fit(self, data: ModelData, context: ModelContext) -> FitReport:
        artifacts, _ = measure_execution(
            lambda: self._fit(data, context),
            device=context.device,
        )
        return artifacts

    def finalize_summary(
        self, summary: dict, *, metric_payload: dict, context: ModelContext
    ) -> dict:
        tuned = summary["hp_tuned"]
        if not tuned.get("trials") and int(tuned["search"].get("successful_trials", 0) or 0) == 1:
            trial = observed_trial_record(
                int(tuned.get("selected_trial_id", 1) or 1),
                metric_payload,
                {},
            )
            trial.pop("seed")
            trial.pop("hparams")
            tuned["trials"] = [trial]
        if getattr(context.args, "model_entrypoint", None) or self.method_name != "graphany_arxiv":
            return summary
        for trial in tuned.get("trials", []):
            trial["seed"] = int(context.args.seed)
            trial["hparams"] = {
                key: value
                for key, value in vars(context.args).items()
                if key.startswith("graphany_")
            }
        return summary

    def _fit(self, data: ModelData, context: ModelContext) -> FitReport:
        if str(context.dataset_spec.family) != "graph":
            raise ValueError("GraphAny currently supports graph datasets only.")
        split_index = requested_index(context.args)
        print(f"\n=== Evaluating Dataset: {context.dataset_spec.name} ===")
        print(f"[GraphAny] Split index: {split_index}")
        print(
            f"[GraphAny] Frozen checkpoint variant={self.variant}; no per-dataset gradient training."
        )

        graph = data.graph
        if getattr(graph, "x", None) is None:
            raise RuntimeError("GraphAny requires graph.x node features.")
        if getattr(graph, "edge_index", None) is None:
            raise RuntimeError("GraphAny requires graph.edge_index.")
        graph.x = graph.x.to(torch.float32)
        graph = graph.cpu()
        labels = graph.y.view(-1).detach().cpu().long()
        task_type = context.task_type
        num_classes = data.num_classes
        feat_channels = tuple(self.args.graphany_feat_channels)
        pred_channels = tuple(self.args.graphany_pred_channels)
        all_channels = tuple(dict.fromkeys(tuple(feat_channels) + tuple(pred_channels)))

        checkpoint_path = resolve_graphany_checkpoint(self.args)
        checkpoint = _load_checkpoint(checkpoint_path)
        fusion_model = build_graphany_fusion_from_checkpoint(
            checkpoint,
            feat_channels=feat_channels,
            pred_channels=pred_channels,
            entropy=float(self.args.graphany_entropy),
            att_temperature=float(self.args.graphany_attn_temp),
        )
        num_parameters = count_model_parameters(fusion_model)
        fusion_state_dict = {
            key: value.detach().cpu().clone() for key, value in fusion_model.state_dict().items()
        }
        fusion_config = {
            "feat_channels": feat_channels,
            "pred_channels": pred_channels,
            "entropy": float(self.args.graphany_entropy),
            "att_temperature": float(self.args.graphany_attn_temp),
            "n_hidden": int(fusion_model.mlp.lins[0].out_features),
            "n_mlp_layer": len(fusion_model.mlp.lins),
        }

        feature_channels = build_graphany_feature_channels(
            graph,
            n_hops=int(self.args.graphany_n_hops),
            add_self_loop=_as_bool(self.args.graphany_add_self_loop),
            to_bidirected=_as_bool(self.args.graphany_to_bidirected),
        )
        channel_logits = compute_linear_gnn_logits(
            feature_channels,
            labels,
            getattr(graph, "train_mask", None),
            num_classes=num_classes,
            channels=all_channels,
        )
        dist = compute_graphany_distance_features(
            channel_logits,
            feat_channels=feat_channels,
            entropy=float(self.args.graphany_entropy),
            batch_size=int(self.args.graphany_batch_size),
        )
        summary = _build_graphany_summary(
            num_parameters=int(num_parameters),
            task_type=task_type,
        )
        self._fit_state = {
            "channel_logits": {
                key: value.detach().cpu().clone() for key, value in channel_logits.items()
            },
            "dist": dist.detach().cpu().clone(),
            "fusion_state_dict": fusion_state_dict,
            "fusion_config": fusion_config,
            "num_parameters": int(num_parameters),
        }
        return FitReport.from_summary(
            summary,
        )

    def predict(
        self,
        data: ModelData,
        context: ModelContext,
    ) -> Predictions:
        predictions, _ = measure_execution(
            lambda: self._predict(data, context),
            device=context.device,
        )
        return predictions

    def _predict(
        self,
        data: ModelData,
        context: ModelContext,
    ) -> Predictions:
        del data
        channel_logits = self._fit_state.get("channel_logits")
        dist = self._fit_state.get("dist")
        fusion_state_dict = self._fit_state.get("fusion_state_dict")
        fusion_config = self._fit_state.get("fusion_config")
        if not isinstance(channel_logits, dict) or not isinstance(dist, torch.Tensor):
            raise RuntimeError("GraphAny fit did not retain channel logits and distance features.")
        if not isinstance(fusion_state_dict, dict) or not isinstance(fusion_config, dict):
            raise RuntimeError("GraphAny fit did not retain the frozen fusion checkpoint.")

        model = GraphAnyFusion(**fusion_config).to(context.device)
        model.load_state_dict(fusion_state_dict, strict=True)
        model.eval()
        batch_size = max(
            1,
            int(
                getattr(self.args, "graphany_batch_size", GRAPHANY_DEFAULTS["graphany_batch_size"])
            ),
        )
        num_nodes = int(dist.size(0))
        outputs: list[Tensor] = []
        with torch.no_grad():
            for start in range(0, num_nodes, batch_size):
                stop = min(start + batch_size, num_nodes)
                batch_logits = {
                    key: value[start:stop].to(context.device)
                    for key, value in channel_logits.items()
                }
                batch_dist = dist[start:stop].to(context.device)
                fused, _attention = model(batch_logits, dist=batch_dist)
                outputs.append(fused.detach().cpu())
        if not outputs:
            raise RuntimeError("GraphAny prediction received an empty graph.")
        logits = torch.cat(outputs, dim=0)
        predictions = predict_node_labels_from_logits(logits).detach().cpu().clone()
        num_parameters = int(self._fit_state.get("num_parameters", count_model_parameters(model)))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Predictions(
            logits=logits.detach().cpu().clone(),
            predictions=predictions,
            num_parameters=int(num_parameters),
        )


__all__ = [
    "GRAPHANY_DEFAULTS",
    "GRAPHANY_VARIANTS",
    "GraphAnyFusion",
    "GraphAnyMLP",
    "GraphAnyMethod",
    "build_graphany_feature_channels",
    "build_graphany_fusion_from_checkpoint",
    "compute_graphany_distance_features",
    "compute_linear_gnn_logits",
    "prepare_graphany_edge_index",
]
