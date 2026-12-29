"""Self-contained GCN method."""

from __future__ import annotations

from .settings import (
    GCN_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)

from .layers import (
    build_norm as _build_norm,
)
from .layers import (
    build_optional_transform as _build_optional_transform,
)
from .layers import (
    build_residual_projection as _build_residual_projection,
)


def apply_gcn_defaults(args: Any) -> Any:
    return GCN_SETTINGS.apply(args)


class GCNNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float,
        norm_type: str,
        use_residual: bool,
        use_pre_transform: bool,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        self.dropout = float(dropout)
        self.use_residual = bool(use_residual)
        self.pre_transform = _build_optional_transform(use_pre_transform, in_dim)
        self.convs = nn.ModuleList()
        hidden_dims: list[int] = []
        hidden_input_dims: list[int] = []
        self.convs.append(GCNConv(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        hidden_dims.append(int(hidden_dim))
        hidden_input_dims.append(int(in_dim))
        for _ in range(num_layers - 1):
            hidden_dims.append(int(hidden_dim))
            hidden_input_dims.append(int(hidden_dim))
        self.output_proj = nn.Linear(hidden_dim, out_dim)
        self.norms = nn.ModuleList(
            norm
            for norm in (_build_norm(norm_type, dim) for dim in hidden_dims)
            if norm is not None
        )
        self.residual_projs = nn.ModuleList(
            _build_residual_projection(in_dim=src_dim, out_dim=dst_dim)
            for src_dim, dst_dim in zip(hidden_input_dims, hidden_dims)
        )

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        x = features
        if self.pre_transform is not None:
            x = self.pre_transform(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        edge_index = graph.edge_index
        norm_idx = 0
        for idx, conv in enumerate(self.convs):
            residual = x
            x = conv(x, edge_index)
            if self.use_residual:
                x = x + self.residual_projs[idx](residual)
            if len(self.norms) > 0:
                x = self.norms[norm_idx](x)
                norm_idx += 1
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_proj(x)


class GCNMethod(NodeClassificationMethod):
    settings = GCN_SETTINGS
    display_name = get_method_spec("gcn").display_name
    method_family = get_method_spec("gcn").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_gcn_defaults(args)
        self.method_name = "gcn"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        num_layers = int(getattr(args, "num_layers", 2))
        return GCNNet(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 64)),
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=float(getattr(args, "feat_drop", 0.5)),
            norm_type=str(getattr(args, "norm_type", "none")),
            use_residual=bool(getattr(args, "use_residual", False)),
            use_pre_transform=bool(getattr(args, "use_pre_transform", False)),
        ).to(args.device)
