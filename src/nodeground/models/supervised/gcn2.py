"""Self-contained GCNII / GCN2 method."""

from __future__ import annotations

from .settings import (
    GCN2_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCN2Conv

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)

from .layers import (
    build_norm as _build_norm,
)
from .layers import (
    build_optional_transform as _build_optional_transform,
)


def apply_gcn2_defaults(args: Any) -> Any:
    return GCN2_SETTINGS.apply(args)


class GCN2Net(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float,
        alpha: float,
        theta: float,
        shared_weights: bool,
        norm_type: str,
        use_residual: bool,
        use_pre_transform: bool,
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.use_residual = bool(use_residual)
        self.pre_transform = _build_optional_transform(use_pre_transform, in_dim)
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.norms = nn.ModuleList(
            norm
            for norm in (_build_norm(norm_type, hidden_dim) for _ in range(max(1, int(num_layers))))
            if norm is not None
        )
        self.convs = nn.ModuleList(
            [
                GCN2Conv(
                    channels=hidden_dim,
                    alpha=float(alpha),
                    theta=float(theta),
                    layer=layer_idx + 1,
                    shared_weights=bool(shared_weights),
                )
                for layer_idx in range(max(1, int(num_layers)))
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        edge_index = graph.edge_index
        x = features
        if self.pre_transform is not None:
            x = self.pre_transform(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.input_proj(x)
        x = F.relu(x)
        x0 = x
        norm_idx = 0
        for conv in self.convs:
            residual = x
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, x0, edge_index)
            if self.use_residual:
                x = x + residual
            if len(self.norms) > 0:
                x = self.norms[norm_idx](x)
                norm_idx += 1
            x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_proj(x)


class GCN2Method(NodeClassificationMethod):
    settings = GCN2_SETTINGS
    display_name = get_method_spec("gcn2").display_name
    method_family = get_method_spec("gcn2").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_gcn2_defaults(args)
        self.method_name = "gcn2"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        num_layers = int(getattr(args, "num_layers", 16))
        return GCN2Net(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 64)),
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=float(getattr(args, "feat_drop", 0.6)),
            alpha=float(getattr(args, "gcn2_alpha", 0.1)),
            theta=float(getattr(args, "gcn2_theta", 0.5)),
            shared_weights=bool(getattr(args, "gcn2_shared_weights", True)),
            norm_type=str(getattr(args, "norm_type", "none")),
            use_residual=bool(getattr(args, "use_residual", False)),
            use_pre_transform=bool(getattr(args, "use_pre_transform", False)),
        ).to(args.device)
