"""Self-contained GPRGNN method."""

from __future__ import annotations

from .settings import (
    GPRGNN_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)


def apply_gprgnn_defaults(args: Any) -> Any:
    return GPRGNN_SETTINGS.apply(args)


class GPRPropagation(MessagePassing):
    def __init__(
        self,
        *,
        k: int,
        alpha: float,
        init_mode: str = "ppr",
    ) -> None:
        super().__init__(aggr="add")
        self.k = int(k)
        self.alpha = float(alpha)
        self.init_mode = str(init_mode).strip().lower()
        self.gamma = nn.Parameter(self._init_gamma())

    def _init_gamma(self) -> torch.Tensor:
        gamma = torch.zeros(self.k + 1, dtype=torch.float32)
        if self.init_mode == "ppr":
            for k in range(self.k + 1):
                gamma[k] = self.alpha * ((1.0 - self.alpha) ** k)
            gamma[-1] = (1.0 - self.alpha) ** self.k
        elif self.init_mode == "sgc":
            gamma[self.k] = 1.0
        elif self.init_mode == "random":
            bound = (3.0 / float(self.k + 1)) ** 0.5
            gamma = torch.empty(self.k + 1, dtype=torch.float32).uniform_(-bound, bound)
            gamma = gamma / gamma.abs().sum().clamp_min(1e-12)
        else:
            raise ValueError(f"Unsupported gpr_init={self.init_mode!r}.")
        return gamma

    def forward(self, x: torch.Tensor, edge_index) -> torch.Tensor:
        edge_index, edge_weight = gcn_norm(
            edge_index,
            edge_weight=None,
            num_nodes=x.size(0),
            add_self_loops=True,
            dtype=x.dtype,
        )
        hidden = x
        out = self.gamma[0] * hidden
        for step in range(1, self.k + 1):
            hidden = self.propagate(edge_index, x=hidden, edge_weight=edge_weight)
            out = out + self.gamma[step] * hidden
        return out

    def message(self, x_j: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return edge_weight.view(-1, 1) * x_j


class GPRGNNNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float,
        prop_dropout: float,
        gpr_k: int,
        gpr_alpha: float,
        gpr_init: str,
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.prop_dropout = float(prop_dropout)
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.propagation = GPRPropagation(
            k=int(gpr_k),
            alpha=float(gpr_alpha),
            init_mode=str(gpr_init),
        )

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        x = features
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        if self.prop_dropout > 0:
            x = F.dropout(x, p=self.prop_dropout, training=self.training)
        x = self.propagation(x, graph.edge_index)
        return x


class GPRGNNMethod(NodeClassificationMethod):
    settings = GPRGNN_SETTINGS
    display_name = get_method_spec("gprgnn").display_name
    method_family = get_method_spec("gprgnn").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_gprgnn_defaults(args)
        self.method_name = "gprgnn"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return GPRGNNNet(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 64)),
            out_dim=out_dim,
            dropout=float(getattr(args, "feat_drop", 0.5)),
            prop_dropout=float(getattr(args, "prop_drop", 0.0)),
            gpr_k=int(getattr(args, "gpr_k", 10)),
            gpr_alpha=float(getattr(args, "gpr_alpha", 0.1)),
            gpr_init=str(getattr(args, "gpr_init", "ppr")),
        ).to(args.device)
