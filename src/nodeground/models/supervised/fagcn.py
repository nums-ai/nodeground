"""Self-contained FAGCN method built with PyG's FAConv operator."""

from __future__ import annotations

from .settings import (
    FAGCN_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import FAConv
from torch_geometric.utils import remove_self_loops

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)


def apply_fagcn_defaults(args: Any) -> Any:
    return FAGCN_SETTINGS.apply(args)


class FAGCNNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float,
        eps: float,
        edge_dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        self.dropout = float(dropout)
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            FAConv(
                hidden_dim,
                eps=float(eps),
                dropout=float(edge_dropout),
                cached=True,
                add_self_loops=False,
            )
            for _ in range(num_layers)
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)
        self.register_buffer("_edge_index", None, persistent=False)

    def prepare_model(self, graph) -> None:
        edge_index, _ = remove_self_loops(graph.edge_index)
        self._edge_index = edge_index

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        edge_index = self._edge_index
        if edge_index is None:
            edge_index, _ = remove_self_loops(graph.edge_index)

        x = F.dropout(features, p=self.dropout, training=self.training)
        x = F.relu(self.input_proj(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        initial_hidden = x
        for conv in self.convs:
            x = conv(x, initial_hidden, edge_index)
        return self.output_proj(x)


class FAGCNMethod(NodeClassificationMethod):
    settings = FAGCN_SETTINGS
    display_name = get_method_spec("fagcn").display_name
    method_family = get_method_spec("fagcn").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_fagcn_defaults(args)
        self.method_name = "fagcn"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return FAGCNNet(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 32)),
            out_dim=out_dim,
            num_layers=int(getattr(args, "num_layers", 2)),
            dropout=float(getattr(args, "feat_drop", 0.5)),
            eps=float(getattr(args, "fagcn_eps", 0.3)),
            edge_dropout=float(getattr(args, "fagcn_edge_drop", 0.5)),
        ).to(args.device)
