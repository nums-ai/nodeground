"""Independent LINKX implementation following the paper's model equations."""

from __future__ import annotations

from .settings import (
    LINKX_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import remove_self_loops

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)


def apply_linkx_defaults(args: Any) -> Any:
    return LINKX_SETTINGS.apply(args)


class _DenseMLP(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        dims = [int(in_dim)]
        dims.extend(int(hidden_dim) for _ in range(num_layers - 1))
        dims.append(int(out_dim))
        self.layers = nn.ModuleList(
            nn.Linear(src_dim, dst_dim) for src_dim, dst_dim in zip(dims[:-1], dims[1:])
        )
        self.norms = nn.ModuleList(nn.BatchNorm1d(int(hidden_dim)) for _ in range(num_layers - 1))
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer_index, layer in enumerate(self.layers):
            x = layer(x)
            if layer_index < len(self.layers) - 1:
                x = self.norms[layer_index](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class _SparseAdjacencyMLP(nn.Module):
    def __init__(self, *, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("linkx_num_adj_layers must be >= 1.")
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.input_proj: nn.Linear | None = None
        self.hidden_layers = nn.ModuleList(
            nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layers - 1)
        )
        self.norms = nn.ModuleList(
            nn.BatchNorm1d(self.hidden_dim) for _ in range(self.num_layers - 1)
        )

    def prepare(self, *, num_nodes: int, device: torch.device, dtype: torch.dtype) -> None:
        if self.input_proj is None:
            self.input_proj = nn.Linear(
                int(num_nodes),
                self.hidden_dim,
                device=device,
                dtype=dtype,
            )
            return
        if self.input_proj.in_features != int(num_nodes):
            raise ValueError(
                "A prepared LINKX model cannot be reused with a different number of nodes: "
                f"expected {self.input_proj.in_features}, got {int(num_nodes)}."
            )

    def forward(self, adjacency: torch.Tensor) -> torch.Tensor:
        if self.input_proj is None:
            raise RuntimeError("LINKX adjacency encoder must be prepared before forward().")
        x = torch.sparse.mm(adjacency, self.input_proj.weight.t())
        if self.input_proj.bias is not None:
            x = x + self.input_proj.bias
        for norm, layer in zip(self.norms, self.hidden_layers):
            x = F.relu(norm(x))
            x = layer(x)
        return x


class LINKXNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        num_adj_layers: int,
        num_feat_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.adjacency_encoder = _SparseAdjacencyMLP(
            hidden_dim=hidden_dim,
            num_layers=num_adj_layers,
        )
        self.feature_encoder = _DenseMLP(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_feat_layers,
            dropout=0.0,
        )
        self.fusion = nn.Linear(2 * hidden_dim, hidden_dim)
        self.output_mlp = _DenseMLP(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.register_buffer("_adjacency", None, persistent=False)
        self._num_nodes: int | None = None

    def prepare_model(self, graph) -> None:
        num_nodes = int(graph.num_nodes)
        if num_nodes < 1:
            raise ValueError("LINKX requires a graph with at least one node.")
        device = self.fusion.weight.device
        dtype = self.fusion.weight.dtype
        self.adjacency_encoder.prepare(
            num_nodes=num_nodes,
            device=device,
            dtype=dtype,
        )

        edge_index, _ = remove_self_loops(graph.edge_index)
        source, target = edge_index.to(device=device)
        indices = torch.stack((target, source), dim=0)
        values = torch.ones(indices.size(1), device=device, dtype=dtype)
        adjacency = torch.sparse_coo_tensor(
            indices,
            values,
            size=(num_nodes, num_nodes),
            device=device,
            dtype=dtype,
        ).coalesce()
        if adjacency._nnz() > 0:
            adjacency = torch.sparse_coo_tensor(
                adjacency.indices(),
                torch.ones_like(adjacency.values()),
                size=adjacency.size(),
                device=device,
                dtype=dtype,
            ).coalesce()
        self._adjacency = adjacency
        self._num_nodes = num_nodes

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        del graph
        if self._adjacency is None or self._num_nodes is None:
            raise RuntimeError("LINKXNet.prepare_model(graph) must be called before forward().")
        if features.size(0) != self._num_nodes:
            raise ValueError(
                f"LINKX expected {self._num_nodes} feature rows, got {features.size(0)}."
            )

        adjacency_hidden = self.adjacency_encoder(self._adjacency)
        feature_hidden = self.feature_encoder(features)
        fused = self.fusion(torch.cat((adjacency_hidden, feature_hidden), dim=-1))
        fused = F.relu(fused + adjacency_hidden + feature_hidden)
        return self.output_mlp(fused)


class LINKXMethod(NodeClassificationMethod):
    settings = LINKX_SETTINGS
    display_name = get_method_spec("linkx").display_name
    method_family = get_method_spec("linkx").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_linkx_defaults(args)
        self.method_name = "linkx"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return LINKXNet(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 32)),
            out_dim=out_dim,
            num_layers=int(getattr(args, "num_layers", 2)),
            num_adj_layers=int(getattr(args, "linkx_num_adj_layers", 1)),
            num_feat_layers=int(getattr(args, "linkx_num_feat_layers", 1)),
            dropout=float(getattr(args, "feat_drop", 0.5)),
        ).to(args.device)
