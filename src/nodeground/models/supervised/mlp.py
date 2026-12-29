"""Self-contained MLP method."""

from __future__ import annotations

from .settings import (
    MLP_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)

from .layers import build_norm as _build_norm


def apply_mlp_defaults(args: Any) -> Any:
    return MLP_SETTINGS.apply(args)


class MLPNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float,
        norm_type: str,
        use_identity_skip: bool,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        self.dropout = float(dropout)
        self.use_identity_skip = bool(use_identity_skip)

        hidden_dims = [int(hidden_dim) for _ in range(int(num_layers))]
        hidden_input_dims = [int(in_dim)] + [int(hidden_dim) for _ in range(int(num_layers) - 1)]
        self.layers = nn.ModuleList(
            nn.Linear(src_dim, dst_dim) for src_dim, dst_dim in zip(hidden_input_dims, hidden_dims)
        )
        self.norms = nn.ModuleList(
            norm
            for norm in (_build_norm(norm_type, dim) for dim in hidden_dims)
            if norm is not None
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        del graph
        x = features
        norm_idx = 0
        for idx, layer in enumerate(self.layers):
            residual = x
            x = layer(x)
            if self.use_identity_skip and residual.shape == x.shape:
                x = x + residual
            if len(self.norms) > 0:
                x = self.norms[norm_idx](x)
                norm_idx += 1
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_proj(x)


class MLPMethod(NodeClassificationMethod):
    settings = MLP_SETTINGS
    display_name = get_method_spec("mlp").display_name
    method_family = get_method_spec("mlp").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_mlp_defaults(args)
        self.method_name = "mlp"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return MLPNet(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 64)),
            out_dim=out_dim,
            num_layers=int(getattr(args, "num_layers", 2)),
            dropout=float(getattr(args, "feat_drop", 0.5)),
            norm_type=str(getattr(args, "norm_type", "none")),
            use_identity_skip=bool(getattr(args, "use_identity_skip", False)),
        ).to(args.device)
