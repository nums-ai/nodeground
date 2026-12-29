"""Node4All foundation-model baseline.

This adapter follows the official Node4All adaptation path: a pretrained CGT
encoder is frozen, node representations are generated for the target graph, and
only a lightweight predictor is trained on the benchmark split.
"""

from __future__ import annotations

from .settings import (
    NODE4ALL_CHECKPOINT_FILE,
    NODE4ALL_UPSTREAM_COMMIT,
    NODE4ALL_CHECKPOINT_URL,
    NODE4ALL_CHECKPOINT_SHA256,
    NODE4ALL_DEFAULTS,
    _node4all_as_bool as _as_bool,
    _as_norm_tuple,
    NODE4ALL_SETTINGS,
    apply_node4all_defaults,
)

from nodeground.runtime.hparam_search import observed_trial_record

from nodeground.integrity import sha256
from nodeground.models.foundation.checkpoint_cache import download_checkpoint

from nodeground.runtime.types import count_model_parameters
from nodeground.runtime.seeding import requested_index

from nodeground.models.registry import get_method_spec

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Data

from nodeground.models.interface import FitReport, Model, ModelContext, ModelData, Predictions
from nodeground.models.foundation.adaptation import (
    adapt_predictor,
)
from nodeground.models.foundation.adaptation import (
    build_trial_summary as _build_trial_summary,
)
from nodeground.models.foundation.adaptation import (
    has_labeled_train_context as _has_labeled_train_context,
)
from nodeground.models.foundation.adaptation import (
    validate_graph as _validate_adaptation_graph,
)
from nodeground.models.foundation.checkpoint_cache import (
    foundation_checkpoint_cache_dir,
    local_foundation_checkpoint_path,
    require_download_allowed,
)
from nodeground.runtime.resources import ResourceMetrics, add_resource_metrics, measure_execution
from nodeground.runtime.seeding import set_seed
from nodeground.runtime.metrics import (
    predict_node_labels_from_logits,
)
from nodeground.training.node_classification.seeding import _derive_train_seed


@dataclass(frozen=True)
class Node4AllTrialResult:
    predictor_state_dict: dict[str, Tensor]
    num_parameters: int
    hparams: dict[str, Any]
    metric_payload: dict[str, Any]


class Node4AllMLP(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float = 0.0,
        layer_norm: bool = False,
    ) -> None:
        super().__init__()
        if int(num_layers) < 1:
            raise ValueError("Node4AllMLP requires num_layers >= 1.")
        if int(num_layers) == 1:
            self.lins = nn.ModuleList([nn.Linear(int(in_dim), int(out_dim))])
            self.norms = None
        else:
            dims = [int(in_dim)] + [int(hidden_dim)] * (int(num_layers) - 1) + [int(out_dim)]
            self.lins = nn.ModuleList(
                nn.Linear(int(src), int(dst)) for src, dst in zip(dims[:-1], dims[1:])
            )
            self.norms = (
                nn.ModuleList(nn.LayerNorm(int(hidden_dim)) for _ in range(int(num_layers) - 1))
                if bool(layer_norm)
                else None
            )
        self.dropout = float(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.lins:
            layer.reset_parameters()
        if self.norms is not None:
            for norm in self.norms:
                norm.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        for idx, layer in enumerate(self.lins[:-1]):
            x = layer(x)
            if self.norms is not None:
                x = self.norms[idx](x)
            x = F.gelu(x)
            if self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lins[-1](x)


class ScalarToKProjector(nn.Module):
    def __init__(self, k: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.k = int(k)
        self.net = Node4AllMLP(
            in_dim=1,
            hidden_dim=int(hidden_dim),
            out_dim=int(k),
            num_layers=1,
            dropout=float(dropout),
        )

    def reset_parameters(self) -> None:
        self.net.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() == 3 and x.size(-1) == 1:
            x = x.squeeze(-1)
        if x.dim() != 2:
            raise ValueError(
                "Node4All scalar projector expects x with shape [num_nodes, num_features]."
            )
        num_nodes, feat_dim = x.shape
        out = self.net(x.reshape(int(num_nodes) * int(feat_dim), 1))
        return out.view(int(num_nodes), int(feat_dim), self.k)


class KToScalarProjector(nn.Module):
    def __init__(self, k: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.k = int(k)
        self.net = Node4AllMLP(
            in_dim=int(k),
            hidden_dim=int(hidden_dim),
            out_dim=1,
            num_layers=1,
            dropout=float(dropout),
        )

    def reset_parameters(self) -> None:
        self.net.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        *leading, k = x.shape
        if int(k) != self.k:
            raise ValueError(f"Expected final token dim {self.k}, got {k}.")
        out = self.net(x.reshape(-1, self.k))
        return out.reshape(*leading)


class ScalarFFN(nn.Module):
    def __init__(
        self, *, embed_dim: int, hidden_dim: int, is_linear: bool = False, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.net = Node4AllMLP(
            in_dim=int(embed_dim),
            hidden_dim=int(hidden_dim),
            out_dim=int(embed_dim),
            num_layers=1 if bool(is_linear) else 2,
            dropout=float(dropout),
        )

    def reset_parameters(self) -> None:
        self.net.reset_parameters()

    def forward(self, h: Tensor) -> Tensor:
        num_nodes, feat_dim, embed_dim = h.shape
        if int(embed_dim) != self.embed_dim:
            raise ValueError(f"Expected token dim {self.embed_dim}, got {embed_dim}.")
        out = self.net(h.reshape(int(num_nodes) * int(feat_dim), int(embed_dim)))
        return out.view(int(num_nodes), int(feat_dim), int(embed_dim))


class _FixedHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, head_dim: int, attn_dropout: float) -> None:
        super().__init__()
        attn_dim = int(num_heads) * int(head_dim)
        self.q_proj = nn.Linear(int(embed_dim), int(attn_dim))
        self.k_proj = nn.Linear(int(embed_dim), int(attn_dim))
        self.v_proj = nn.Linear(int(embed_dim), int(attn_dim))
        self.out_proj = nn.Linear(int(attn_dim), int(embed_dim))
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.attn_dropout = float(attn_dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(layer.weight)
            if layer is self.out_proj:
                layer.weight.data.mul_(0.1)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        seq_len, batch_size, _ = x.shape
        heads = self.num_heads
        head_dim = self.head_dim
        batch_first = x.transpose(0, 1)
        q = self.q_proj(batch_first).view(batch_size, seq_len, heads, head_dim).transpose(1, 2)
        k = self.k_proj(batch_first).view(batch_size, seq_len, heads, head_dim).transpose(1, 2)
        v = self.v_proj(batch_first).view(batch_size, seq_len, heads, head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(head_dim))
        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=self.attn_dropout, training=self.training)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, heads * head_dim)
        return self.out_proj(out).transpose(0, 1)


class LayerwiseTransformerSummary(nn.Module):
    def __init__(
        self,
        *,
        embed_dim: int,
        num_layers: int = 2,
        nhead: int = 4,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        self.attn = nn.ModuleList(
            _FixedHeadSelfAttention(
                embed_dim=int(embed_dim),
                num_heads=int(nhead),
                head_dim=int(embed_dim),
                attn_dropout=float(attn_dropout),
            )
            for _ in range(int(num_layers))
        )
        self.attn_norm = nn.ModuleList(nn.LayerNorm(int(embed_dim)) for _ in range(int(num_layers)))
        self.ffn = nn.ModuleList(
            nn.Sequential(
                nn.Linear(int(embed_dim), int(embed_dim) * int(ff_mult)),
                nn.GELU(),
                nn.Dropout(float(ffn_dropout)),
                nn.Linear(int(embed_dim) * int(ff_mult), int(embed_dim)),
            )
            for _ in range(int(num_layers))
        )
        self.ffn_norm = nn.ModuleList(nn.LayerNorm(int(embed_dim)) for _ in range(int(num_layers)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, int(embed_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        for attn in self.attn:
            attn.reset_parameters()
        for norm in self.attn_norm:
            norm.reset_parameters()
        for ffn in self.ffn:
            for module in ffn.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        for norm in self.ffn_norm:
            norm.reset_parameters()

    def forward(self, h_seq: Tensor) -> Tensor:
        num_nodes, feat_dim, layer_count, embed_dim = h_seq.shape
        batch = int(num_nodes) * int(feat_dim)
        x = h_seq.view(batch, int(layer_count), int(embed_dim)).transpose(0, 1)
        cls = self.cls_token.expand(1, batch, int(embed_dim))
        y = torch.cat([cls, x], dim=0)
        for idx, ffn in enumerate(self.ffn):
            y = y + torch.tanh(self.attn[idx](y))
            y = y + torch.tanh(ffn(y))
        cls_out = y[0]
        return cls_out.view(int(num_nodes), int(feat_dim), int(embed_dim))


class CGTAggregation(nn.Module):
    def __init__(
        self,
        *,
        n_hops: int,
        hop_dim: int,
        n_filters: int,
        filter_norms: Sequence[str] | None = None,
        use_self_loops: bool = True,
    ) -> None:
        super().__init__()
        self.n_hops = int(n_hops)
        self.hop_dim = int(hop_dim)
        self.n_filters = int(n_filters)
        self.use_self_loops = bool(use_self_loops)
        if self.n_hops < 1 or self.hop_dim < 1 or self.n_filters < 1:
            raise ValueError("n_hops, hop_dim, and n_filters must be >= 1.")
        self.filter_norms = self._normalize_filter_norms(filter_norms)
        if len(self.filter_norms) == 1 and self.n_filters > 1:
            self.filter_norms = self.filter_norms * self.n_filters
        if len(self.filter_norms) != self.n_filters:
            raise ValueError(
                f"node4all_cgt_filters={self.n_filters} must match len(node4all_cgt_norms)={len(self.filter_norms)}."
            )

    @staticmethod
    def _normalize_filter_norms(filter_norms: Sequence[str] | None) -> list[str]:
        if filter_norms is None:
            norms = ["sym"]
        elif isinstance(filter_norms, str):
            norms = [item.strip().lower() for item in str(filter_norms).split(",") if item.strip()]
        else:
            norms = [str(item).strip().lower() for item in filter_norms if str(item).strip()]
        if not norms:
            norms = ["sym"]
        if "all" in norms:
            return ["sym", "rw", "none"]
        allowed = {"sym", "rw", "none"}
        bad = [name for name in norms if name not in allowed]
        if bad:
            raise ValueError(f"Unsupported Node4All CGT normalization(s): {bad}.")
        return norms

    @staticmethod
    def _one_hop_aggregate(
        src: Tensor, dst: Tensor, norm: Tensor, h: Tensor, num_nodes: int
    ) -> Tensor:
        edge_count = int(src.numel())
        if edge_count == 0:
            return h
        msg = h[src] * norm.view(edge_count, 1, 1)
        out = h.new_zeros(int(num_nodes), h.size(1), h.size(2))
        out.index_add_(0, dst, msg)
        return out

    @staticmethod
    def _compute_norm(
        src: Tensor, dst: Tensor, num_nodes: int, norm_type: str, dtype: torch.dtype
    ) -> Tensor:
        edge_count = int(src.numel())
        if edge_count == 0:
            return src.new_zeros((0,), dtype=dtype)
        one = src.new_ones(edge_count, dtype=dtype)
        if norm_type == "none":
            return one
        if norm_type == "rw":
            deg = src.new_zeros(int(num_nodes), dtype=dtype)
            deg.scatter_add_(0, src, one)
            deg_inv = deg.pow(-1.0)
            deg_inv[torch.isinf(deg_inv)] = 0
            return deg_inv[src]
        deg = src.new_zeros(int(num_nodes), dtype=dtype)
        deg.scatter_add_(0, dst, one)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
        return deg_inv_sqrt[src] * deg_inv_sqrt[dst]

    def forward(self, edge_index: Tensor, h: Tensor, num_nodes: int | None = None) -> Tensor:
        num_input_nodes, _feat_dim, token_dim = h.shape
        if num_nodes is None:
            num_nodes = int(num_input_nodes)
        expected_dim = self.n_hops * self.hop_dim * self.n_filters
        if int(token_dim) != int(expected_dim):
            raise ValueError(f"K={token_dim} must equal n_hops*hop_dim*n_filters={expected_dim}.")
        src, dst = edge_index.to(device=h.device, dtype=torch.long)
        if not self.use_self_loops:
            keep = src != dst
            src = src[keep]
            dst = dst[keep]
        if int(src.numel()) == 0:
            return h
        norms_by_type = {
            name: self._compute_norm(src, dst, int(num_nodes), name, dtype=h.dtype)
            for name in set(self.filter_norms)
        }
        outputs = []
        for group_idx in range(self.n_filters):
            group_start = group_idx * self.n_hops * self.hop_dim
            group_end = group_start + (self.n_hops * self.hop_dim)
            tmp = h[:, :, group_start:group_end]
            norm = norms_by_type[self.filter_norms[group_idx]]
            for hop_depth in range(self.n_hops):
                hop_start = hop_depth * self.hop_dim
                hop_end = hop_start + self.hop_dim
                outputs.append(tmp[:, :, hop_start:hop_end])
                if hop_depth < self.n_hops - 1:
                    tmp = self._one_hop_aggregate(src, dst, norm, tmp, int(num_nodes))
        return torch.cat(outputs, dim=2)


class CGTLayer(nn.Module):
    def __init__(
        self,
        *,
        embed_dim: int,
        ffn_dropout: float = 0.0,
        is_linear: bool = False,
        n_hops: int = 1,
        hop_dim: int = 1,
        n_filters: int = 1,
        filter_norms: Sequence[str] | None = None,
        use_self_loops: bool = True,
    ) -> None:
        super().__init__()
        self.agg = CGTAggregation(
            n_hops=int(n_hops),
            hop_dim=int(hop_dim),
            n_filters=int(n_filters),
            filter_norms=filter_norms,
            use_self_loops=bool(use_self_loops),
        )
        self.ffn = ScalarFFN(
            embed_dim=int(embed_dim),
            hidden_dim=int(embed_dim) * 4,
            is_linear=bool(is_linear),
            dropout=float(ffn_dropout),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.ffn.reset_parameters()

    def forward(self, edge_index: Tensor, h: Tensor, num_nodes: int | None = None) -> Tensor:
        return self.ffn(self.agg(edge_index, h, num_nodes=num_nodes))


class ChannelGraphBase(nn.Module):
    def __init__(
        self,
        *,
        num_layers: int,
        embed_dim: int,
        ffn_dropout: float,
        layer_cls: type[nn.Module],
        layer_kwargs: Mapping[str, Any],
        summary_num_layers: int = 2,
        summary_nhead: int = 4,
        summary_ff_mult: int = 4,
        summary_attn_dropout: float | None = None,
    ) -> None:
        super().__init__()
        if int(num_layers) < 1:
            raise ValueError("Node4All encoder requires num_layers >= 1.")
        self.num_layers = int(num_layers)
        self.embed_dim = int(embed_dim)
        proj_hidden_dim = int(embed_dim) * 2
        self.in_proj = ScalarToKProjector(
            k=int(embed_dim), hidden_dim=proj_hidden_dim, dropout=float(ffn_dropout)
        )
        self.out_proj = KToScalarProjector(
            k=int(embed_dim), hidden_dim=proj_hidden_dim, dropout=float(ffn_dropout)
        )
        self.layers = nn.ModuleList(
            layer_cls(embed_dim=int(embed_dim), **dict(layer_kwargs))
            for _ in range(int(num_layers))
        )
        self.layerwise_summary = LayerwiseTransformerSummary(
            embed_dim=int(embed_dim),
            num_layers=int(summary_num_layers),
            nhead=int(summary_nhead),
            attn_dropout=float(
                ffn_dropout if summary_attn_dropout is None else summary_attn_dropout
            ),
            ffn_dropout=float(ffn_dropout),
            ff_mult=int(summary_ff_mult),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.in_proj.reset_parameters()
        self.out_proj.reset_parameters()
        for layer in self.layers:
            layer.reset_parameters()
        self.layerwise_summary.reset_parameters()

    def forward(self, x: Tensor, edge_index: Tensor, num_nodes: int | None = None) -> Tensor:
        if x.dim() != 2:
            raise ValueError("Node4All encoder expects x with shape [num_nodes, num_features].")
        if num_nodes is None:
            num_nodes = int(x.size(0))
        h = self.in_proj(x)
        states = [h]
        for layer in self.layers:
            h = layer(edge_index, h, num_nodes=int(num_nodes))
            states.append(h)
        h_seq = torch.stack(states, dim=2)
        h_cls = self.layerwise_summary(h_seq)
        return self.out_proj(h_cls)


class CGTEncoder(ChannelGraphBase):
    def __init__(
        self,
        *,
        num_layers: int,
        n_hops: int,
        n_filters: int,
        ffn_dropout: float = 0.5,
        is_linear: bool = False,
        filter_norms: Sequence[str] | None = None,
        use_self_loops: bool = True,
        summary_attn_dropout: float | None = None,
    ) -> None:
        n_hops = int(n_hops)
        n_filters = int(n_filters)
        if n_hops < 1 or n_filters < 1:
            raise ValueError("node4all_cgt_hops and node4all_cgt_filters must be >= 1.")
        embed_dim = n_hops * n_filters
        super().__init__(
            num_layers=int(num_layers),
            embed_dim=int(embed_dim),
            ffn_dropout=float(ffn_dropout),
            layer_cls=CGTLayer,
            layer_kwargs={
                "ffn_dropout": float(ffn_dropout),
                "is_linear": bool(is_linear),
                "n_hops": int(n_hops),
                "hop_dim": 1,
                "n_filters": int(n_filters),
                "filter_norms": filter_norms,
                "use_self_loops": bool(use_self_loops),
            },
            summary_attn_dropout=summary_attn_dropout,
        )


class Node4AllPredictor(nn.Module):
    def __init__(self, *, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if module is self:
                continue
            if isinstance(module, nn.Linear) or isinstance(module, nn.LayerNorm):
                module.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def node4all_cache_dir() -> Path:
    return foundation_checkpoint_cache_dir("node4all")


def _verify_checkpoint_sha(path: Path, expected_sha: str) -> None:
    actual = sha256(Path(path))
    if expected_sha and str(actual).lower() != str(expected_sha).lower():
        raise RuntimeError(
            f"Node4All checkpoint SHA256 mismatch for {path}: expected {expected_sha}, got {actual}."
        )


def resolve_node4all_checkpoint(args: Any) -> Path:
    expected_sha = str(
        getattr(args, "node4all_checkpoint_sha256", None) or NODE4ALL_CHECKPOINT_SHA256
    )
    explicit_path = getattr(args, "node4all_checkpoint_path", None)
    if explicit_path:
        path = Path(explicit_path)
        _verify_checkpoint_sha(path, expected_sha)
        return path
    local_path = local_foundation_checkpoint_path("node4all", NODE4ALL_CHECKPOINT_FILE, args=args)
    if local_path is not None:
        _verify_checkpoint_sha(local_path, expected_sha)
        return local_path
    cache_dir = Path(getattr(args, "node4all_checkpoint_cache_dir", node4all_cache_dir()))
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache_dir / NODE4ALL_CHECKPOINT_FILE
    if not checkpoint_path.exists():
        require_download_allowed(args, checkpoint_path)
        download_checkpoint(NODE4ALL_CHECKPOINT_URL, checkpoint_path)
    _verify_checkpoint_sha(checkpoint_path, expected_sha)
    return checkpoint_path


def node4all_hparams(args: Any) -> dict[str, Any]:
    return {
        "node4all_predictor_type": str(getattr(args, "node4all_predictor_type", "mlp")),
        "hidden_dim": int(getattr(args, "hidden_dim", 512)),
        "predictor_lr": float(getattr(args, "predictor_lr", 1e-3)),
        "predictor_weight_decay": float(getattr(args, "predictor_weight_decay", 0.0)),
        "predictor_max_epochs": int(getattr(args, "predictor_max_epochs", 2500)),
        "predictor_patience": int(getattr(args, "predictor_patience", 200)),
    }


def build_node4all_encoder(args: Any, checkpoint_path: Path, device: Any) -> CGTEncoder:
    expected_embed_dim = int(getattr(args, "node4all_cgt_hops", 8)) * int(
        getattr(args, "node4all_cgt_filters", 1)
    )
    configured_embed_dim = int(getattr(args, "node4all_embed_dim", expected_embed_dim))
    if configured_embed_dim != expected_embed_dim:
        raise ValueError(
            "Node4All official CGT checkpoint requires node4all_embed_dim == "
            "node4all_cgt_hops * node4all_cgt_filters."
        )
    encoder = CGTEncoder(
        num_layers=int(getattr(args, "node4all_enc_num_layers", 10)),
        n_hops=int(getattr(args, "node4all_cgt_hops", 8)),
        n_filters=int(getattr(args, "node4all_cgt_filters", 1)),
        ffn_dropout=float(getattr(args, "node4all_feat_drop", 0.5)),
        filter_norms=_as_norm_tuple(getattr(args, "node4all_cgt_norms", ("sym",))),
        use_self_loops=_as_bool(getattr(args, "node4all_cgt_use_self_loops", True)),
        summary_attn_dropout=float(getattr(args, "node4all_attn_drop", 0.2)),
    ).to(device)
    state = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    if (
        isinstance(state, Mapping)
        and "state_dict" in state
        and isinstance(state["state_dict"], Mapping)
    ):
        state = state["state_dict"]
    if not isinstance(state, Mapping):
        raise RuntimeError(
            f"Node4All checkpoint at {checkpoint_path} did not load as a state dictionary."
        )
    try:
        encoder.load_state_dict(dict(state), strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Node4All checkpoint is incompatible with the requested CGT config "
            f"(enc_layers={getattr(args, 'node4all_enc_num_layers', 10)}, "
            f"cgt_hops={getattr(args, 'node4all_cgt_hops', 8)}, "
            f"cgt_filters={getattr(args, 'node4all_cgt_filters', 1)})."
        ) from exc
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    return encoder


def node4all_feature_chunks(
    num_nodes: int, num_features: int, feature_budget: int
) -> list[tuple[int, int]]:
    if int(feature_budget) <= 0:
        return [(0, int(num_features))]
    max_feats = max(1, int(feature_budget) // max(1, int(num_nodes)))
    if max_feats >= int(num_features):
        return [(0, int(num_features))]
    chunks = []
    start = 0
    while start < int(num_features):
        end = min(int(num_features), start + int(max_feats))
        chunks.append((int(start), int(end)))
        start = int(end)
    return chunks


@torch.no_grad()
def node4all_encode_features(
    encoder: CGTEncoder,
    graph: Data,
    *,
    feature_budget: int,
) -> Tensor:
    if getattr(graph, "x", None) is None:
        raise RuntimeError("Node4All requires graph.x node features.")
    if getattr(graph, "edge_index", None) is None:
        raise RuntimeError("Node4All requires graph.edge_index.")
    encoder.eval()
    x = graph.x
    edge_index = graph.edge_index
    num_nodes = int(getattr(graph, "num_nodes", x.size(0)) or x.size(0))
    chunks = node4all_feature_chunks(num_nodes, int(x.size(1)), int(feature_budget))
    if len(chunks) == 1:
        return encoder(x, edge_index, num_nodes=num_nodes).detach()
    outputs = []
    for start, end in chunks:
        outputs.append(encoder(x[:, start:end], edge_index, num_nodes=num_nodes).detach())
    return torch.cat(outputs, dim=1).detach()


class Node4AllMethod(Model):
    settings = NODE4ALL_SETTINGS
    display_name = get_method_spec("node4all").display_name
    method_family = get_method_spec("node4all").family
    supported_families = ("graph",)
    input_structure = "graph"

    def __init__(self, args) -> None:
        self.args = apply_node4all_defaults(args)
        self.method_name = "node4all"

    def _make_predictor(
        self, *, args: Any, in_dim: int, out_dim: int, device: Any
    ) -> Node4AllPredictor:
        return Node4AllPredictor(
            in_dim=int(in_dim),
            hidden_dim=int(getattr(args, "hidden_dim", 512)),
            out_dim=int(out_dim),
            dropout=float(getattr(args, "node4all_feat_drop", 0.5)),
        ).to(device)

    def _run_trial(
        self,
        *,
        trial_args: Any,
        graph: Data,
        encoder: CGTEncoder,
        task_type: str,
        num_classes: int,
        encoder_num_parameters: int,
        device: Any,
        evaluate,
    ) -> tuple[Node4AllTrialResult, ResourceMetrics, ResourceMetrics]:
        representation, embed_resource = measure_execution(
            lambda: node4all_encode_features(
                encoder,
                graph,
                feature_budget=int(getattr(trial_args, "node4all_feature_budget", 1_000_000)),
            ).detach(),
            device=device,
        )
        predictor = self._make_predictor(
            args=trial_args,
            in_dim=int(representation.size(1)),
            out_dim=int(num_classes),
            device=device,
        )
        adapted, train_resource, eval_resource = adapt_predictor(
            predictor=predictor,
            features=representation,
            graph=graph,
            task_type=task_type,
            args=trial_args,
            device=device,
            default_lr=1e-3,
            method_name="Node4All",
            evaluate=evaluate,
        )
        inference_resource = add_resource_metrics(embed_resource, eval_resource)
        hparams = node4all_hparams(trial_args)
        del predictor, representation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (
            Node4AllTrialResult(
                predictor_state_dict=adapted.state_dict,
                num_parameters=int(encoder_num_parameters + adapted.num_parameters),
                hparams=hparams,
                metric_payload=adapted.metric_payload,
            ),
            train_resource,
            inference_resource,
        )

    def fit(self, data: ModelData, context: ModelContext) -> FitReport:
        if str(context.dataset_spec.family) != "graph":
            raise ValueError("Node4All currently supports graph datasets only.")
        split_index = requested_index(context.args)
        train_seed = _derive_train_seed(context.args, context.dataset_spec.name, split_index)
        print(f"\n=== Evaluating Dataset: {context.dataset_spec.name} ===")
        print(f"[Node4All] Split index: {split_index}")
        print("[Node4All] Frozen CGT encoder with lightweight predictor adaptation.")

        graph = data.graph
        graph.x = graph.x.to(torch.float32)
        graph.y = graph.y.view(-1).to(torch.long)
        graph = graph.to(context.device)
        labels_cpu = graph.y.view(-1).detach().cpu().long()
        _, num_classes = _validate_adaptation_graph(
            graph, labels_cpu, method_name="Node4All", num_classes=data.num_classes
        )
        if not _has_labeled_train_context(getattr(graph, "train_mask", None), labels_cpu):
            raise RuntimeError("Node4All requires at least one valid labeled train node.")
        task_type = context.task_type
        checkpoint_path = resolve_node4all_checkpoint(self.args)
        encoder = build_node4all_encoder(self.args, checkpoint_path, context.device)
        encoder_num_parameters = count_model_parameters(encoder)

        set_seed(int(train_seed))
        result, train_resource, inference_resource = self._run_trial(
            trial_args=self.args,
            graph=graph,
            encoder=encoder,
            task_type=task_type,
            num_classes=int(num_classes),
            encoder_num_parameters=int(encoder_num_parameters),
            device=context.device,
            evaluate=context._evaluate_candidate,
        )
        metric_payload = dict(result.metric_payload)
        default_summary = _build_trial_summary(
            metric_payload=metric_payload,
            train_resource=train_resource,
            inference_resource=inference_resource,
            num_parameters=result.num_parameters,
            hparams=result.hparams,
        )
        trial_records = [
            observed_trial_record(
                trial_id=1,
                metric_payload=metric_payload,
                hparams=result.hparams,
                seed=int(train_seed),
            )
        ]
        summary = {
            "default": dict(default_summary),
            "hp_tuned": {
                "selected": dict(default_summary),
                "search": {
                    "fit_stage_gpu_peak_allocated_bytes": max(
                        int(train_resource.gpu_peak_allocated_bytes),
                        int(inference_resource.gpu_peak_allocated_bytes),
                    ),
                    "completed_trials": 1,
                    "successful_trials": 1,
                    "skipped_trials": 0,
                },
                "selected_trial_id": 1,
                "trials": trial_records,
            },
        }
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._fit_state = {
            "graph": graph,
            "selected_args": self.args,
            "selected_predictor_state_dict": dict(result.predictor_state_dict),
            "checkpoint_path": str(checkpoint_path),
            "num_classes": int(num_classes),
        }
        return FitReport.from_summary(
            summary,
        )

    def predict(self, data: ModelData, context: ModelContext) -> Predictions:
        del data
        graph = self._fit_state.get("graph")
        selected_args = self._fit_state.get("selected_args")
        state_dict = self._fit_state.get("selected_predictor_state_dict")
        checkpoint_path = self._fit_state.get("checkpoint_path")
        labels = getattr(graph, "y", None)
        if not isinstance(graph, Data):
            raise RuntimeError("Node4All fit did not retain a prediction graph.")
        if selected_args is None:
            raise RuntimeError("Node4All fit did not retain selected arguments.")
        if not isinstance(state_dict, Mapping):
            raise RuntimeError("Node4All fit did not retain selected predictor state.")
        if checkpoint_path is None:
            raise RuntimeError("Node4All fit did not retain checkpoint path.")
        if not isinstance(labels, Tensor):
            raise RuntimeError("Node4All fit did not retain labels.")
        num_classes = int(self._fit_state.get("num_classes", context.num_classes))
        encoder = build_node4all_encoder(selected_args, Path(checkpoint_path), context.device)
        encoder_num_parameters = count_model_parameters(encoder)
        with torch.no_grad():
            representation = node4all_encode_features(
                encoder,
                graph,
                feature_budget=int(getattr(selected_args, "node4all_feature_budget", 1_000_000)),
            ).detach()
        predictor = self._make_predictor(
            args=selected_args,
            in_dim=int(representation.size(1)),
            out_dim=int(num_classes),
            device=context.device,
        )
        predictor.load_state_dict(dict(state_dict))
        predictor.eval()
        with torch.no_grad():
            logits = predictor(representation)
            predictions = predict_node_labels_from_logits(logits).detach().cpu().long()
            metric_logits = logits.detach().cpu().clone()
        predictor_num_parameters = count_model_parameters(predictor)
        del encoder, predictor, representation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Predictions(
            logits=metric_logits,
            predictions=predictions,
            num_parameters=int(encoder_num_parameters + predictor_num_parameters),
        )


__all__ = [
    "NODE4ALL_CHECKPOINT_FILE",
    "NODE4ALL_CHECKPOINT_SHA256",
    "NODE4ALL_CHECKPOINT_URL",
    "NODE4ALL_DEFAULTS",
    "NODE4ALL_UPSTREAM_COMMIT",
    "CGTAggregation",
    "CGTEncoder",
    "Node4AllMethod",
    "Node4AllPredictor",
    "apply_node4all_defaults",
    "build_node4all_encoder",
    "node4all_encode_features",
    "node4all_feature_chunks",
    "resolve_node4all_checkpoint",
]
