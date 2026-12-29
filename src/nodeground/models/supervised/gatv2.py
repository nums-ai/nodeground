"""Self-contained GATv2 method."""

from __future__ import annotations

from .settings import (
    GATV2_DEFAULTS,
    GATV2_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv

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


def apply_gatv2_defaults(args: Any) -> Any:
    return GATV2_SETTINGS.apply(args)


class GATv2Net(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        attn_dropout: float,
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

        heads = int(num_heads)
        hidden_total_dim = int(hidden_dim)
        if hidden_total_dim % heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_total_dim}) must be divisible by num_heads ({heads}) "
                "when GATv2 uses concat=True."
            )
        hidden_channels = hidden_total_dim // heads
        hidden_out_dim = hidden_channels * heads
        self.convs.append(
            GATv2Conv(
                in_dim,
                hidden_channels,
                heads=heads,
                concat=True,
                dropout=float(attn_dropout),
            )
        )
        in_channels = hidden_out_dim
        for _ in range(num_layers - 1):
            self.convs.append(
                GATv2Conv(
                    in_channels,
                    hidden_channels,
                    heads=heads,
                    concat=True,
                    dropout=float(attn_dropout),
                )
            )
        hidden_dims.append(hidden_out_dim)
        hidden_input_dims.append(int(in_dim))
        for _ in range(num_layers - 1):
            hidden_dims.append(hidden_out_dim)
            hidden_input_dims.append(hidden_out_dim)
        self.output_proj = nn.Linear(hidden_out_dim, out_dim)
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
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_proj(x)


class GATv2Method(NodeClassificationMethod):
    settings = GATV2_SETTINGS
    display_name = get_method_spec("gatv2").display_name
    method_family = get_method_spec("gatv2").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_gatv2_defaults(args)
        self.method_name = "gatv2"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        num_layers = int(getattr(args, "num_layers", 2))
        return GATv2Net(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", GATV2_DEFAULTS["hidden_dim"])),
            out_dim=out_dim,
            num_layers=num_layers,
            num_heads=int(getattr(args, "num_heads", GATV2_DEFAULTS["num_heads"])),
            dropout=float(getattr(args, "feat_drop", GATV2_DEFAULTS["feat_drop"])),
            attn_dropout=float(getattr(args, "attn_drop", GATV2_DEFAULTS["attn_drop"])),
            norm_type=str(getattr(args, "norm_type", "none")),
            use_residual=bool(getattr(args, "use_residual", False)),
            use_pre_transform=bool(getattr(args, "use_pre_transform", False)),
        ).to(args.device)
