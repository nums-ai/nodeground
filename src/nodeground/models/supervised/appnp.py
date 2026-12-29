"""Self-contained APPNP method."""

from __future__ import annotations

from .settings import (
    APPNP_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import APPNP

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)


def apply_appnp_defaults(args: Any) -> Any:
    return APPNP_SETTINGS.apply(args)


class APPNPNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        feat_drop: float,
        appnp_k: int,
        appnp_alpha: float,
        appnp_drop: float,
    ) -> None:
        super().__init__()
        self.feat_drop = float(feat_drop)
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.propagation = APPNP(
            K=int(appnp_k),
            alpha=float(appnp_alpha),
            dropout=float(appnp_drop),
        )

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        x = F.dropout(features, p=self.feat_drop, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.feat_drop, training=self.training)
        x = self.lin2(x)
        return self.propagation(x, graph.edge_index)


class APPNPMethod(NodeClassificationMethod):
    settings = APPNP_SETTINGS
    display_name = get_method_spec("appnp").display_name
    method_family = get_method_spec("appnp").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_appnp_defaults(args)
        self.method_name = "appnp"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return APPNPNet(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 64)),
            out_dim=out_dim,
            feat_drop=float(getattr(args, "feat_drop", 0.5)),
            appnp_k=int(getattr(args, "appnp_k", 10)),
            appnp_alpha=float(getattr(args, "appnp_alpha", 0.1)),
            appnp_drop=float(getattr(args, "appnp_drop", 0.0)),
        ).to(args.device)
