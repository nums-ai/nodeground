"""Self-contained SGFormer method.

This follows the official SGFormer large-graph implementation structure:
one linear all-pair transformer branch, one shallow graph branch, and a
weighted fusion head.
"""

from __future__ import annotations

from .settings import (
    SGFORMER_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.typing import Adj, OptTensor

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)


def apply_sgformer_defaults(args: Any) -> Any:
    return SGFORMER_SETTINGS.apply(args)


def _canonicalize_aggregate(value: str) -> str:
    aggregate = str(value).strip().lower()
    if aggregate not in {"add", "cat"}:
        raise ValueError(f"Invalid SGFormer aggregate={value!r}. Use 'add' or 'cat'.")
    return aggregate


def _linear_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    eps: float = 1e-12,
) -> Tensor:
    query = query / torch.norm(query, p=2).clamp_min(float(eps))
    key = key / torch.norm(key, p=2).clamp_min(float(eps))
    num_nodes = int(query.shape[0])

    key_value = torch.einsum("nhm,nhd->hmd", key, value)
    attention_num = torch.einsum("nhm,hmd->nhd", query, key_value)
    attention_num = attention_num + float(num_nodes) * value

    ones = torch.ones((num_nodes,), dtype=key.dtype, device=key.device)
    key_sum = torch.einsum("nhm,n->hm", key, ones)
    normalizer = torch.einsum("nhm,hm->nh", query, key_sum).unsqueeze(-1)
    normalizer = (normalizer + float(num_nodes)).clamp_min(float(eps))
    return attention_num / normalizer


class SGFormerTransConvLayer(nn.Module):
    """Official SGFormer linear all-pair attention layer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_heads: int,
        use_weight: bool = True,
    ) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.num_heads = int(num_heads)
        self.use_weight = bool(use_weight)
        self.Wq = nn.Linear(int(in_channels), self.out_channels * self.num_heads)
        self.Wk = nn.Linear(int(in_channels), self.out_channels * self.num_heads)
        if self.use_weight:
            self.Wv = nn.Linear(int(in_channels), self.out_channels * self.num_heads)
        else:
            self.Wv = None

    def reset_parameters(self) -> None:
        self.Wq.reset_parameters()
        self.Wk.reset_parameters()
        if self.Wv is not None:
            self.Wv.reset_parameters()

    def forward(self, query_input: Tensor, source_input: Tensor) -> Tensor:
        query = self.Wq(query_input).reshape(-1, self.num_heads, self.out_channels)
        key = self.Wk(source_input).reshape(-1, self.num_heads, self.out_channels)
        if self.Wv is not None:
            value = self.Wv(source_input).reshape(-1, self.num_heads, self.out_channels)
        else:
            value = source_input.reshape(-1, 1, self.out_channels)
        return _linear_attention(query, key, value).mean(dim=1)


class SGFormerTransConv(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        use_residual: bool = True,
        use_weight: bool = True,
        use_act: bool = True,
    ) -> None:
        super().__init__()
        if int(num_layers) < 1:
            raise ValueError("sgformer_trans_num_layers must be >= 1.")
        self.dropout = float(dropout)
        self.use_residual = bool(use_residual)
        self.use_act = bool(use_act)
        self.activation = F.relu
        self.input_proj = nn.Linear(int(in_dim), int(hidden_dim))
        self.norms = nn.ModuleList(
            nn.LayerNorm(int(hidden_dim)) for _ in range(int(num_layers) + 1)
        )
        self.convs = nn.ModuleList(
            SGFormerTransConvLayer(
                int(hidden_dim),
                int(hidden_dim),
                num_heads=int(num_heads),
                use_weight=bool(use_weight),
            )
            for _ in range(int(num_layers))
        )

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        states: list[Tensor] = []
        x = self.input_proj(x)
        x = self.norms[0](x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        states.append(x)

        for idx, conv in enumerate(self.convs):
            x = conv(x, x)
            if self.use_residual:
                x = (x + states[idx]) / 2.0
            x = self.norms[idx + 1](x)
            if self.use_act:
                x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            states.append(x)
        return x


class SGFormerGraphConvLayer(MessagePassing):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_weight: bool = True,
        use_init: bool = False,
    ) -> None:
        super().__init__(aggr="add")
        self.use_weight = bool(use_weight)
        self.use_init = bool(use_init)
        linear_in_channels = 2 * int(in_channels) if self.use_init else int(in_channels)
        self.linear = nn.Linear(linear_in_channels, int(out_channels))

    def reset_parameters(self) -> None:
        self.linear.reset_parameters()

    def forward(self, x: Tensor, edge_index: Adj, x0: Tensor) -> Tensor:
        if isinstance(edge_index, Tensor):
            edge_index, edge_weight = gcn_norm(
                edge_index,
                None,
                x.size(self.node_dim),
                False,
                False,
                self.flow,
                dtype=x.dtype,
            )
            edge_weight = torch.nan_to_num(edge_weight, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            edge_weight = None
            edge_index = gcn_norm(
                edge_index,
                None,
                x.size(self.node_dim),
                False,
                False,
                self.flow,
                dtype=x.dtype,
            )

        x = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        if self.use_init:
            x = torch.cat((x, x0), dim=-1)
            return self.linear(x)
        if self.use_weight:
            return self.linear(x)
        return x

    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        if edge_weight is None:
            return x_j
        return edge_weight.view(-1, 1) * x_j


class SGFormerGraphConv(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        use_residual: bool = True,
        use_weight: bool = True,
        use_init: bool = False,
        use_act: bool = True,
    ) -> None:
        super().__init__()
        if int(num_layers) < 1:
            raise ValueError("sgformer_gnn_num_layers must be >= 1.")
        self.dropout = float(dropout)
        self.use_residual = bool(use_residual)
        self.use_act = bool(use_act)
        self.activation = F.relu
        self.input_proj = nn.Linear(int(in_dim), int(hidden_dim))
        self.norms = nn.ModuleList(
            nn.LayerNorm(int(hidden_dim)) for _ in range(int(num_layers) + 1)
        )
        self.convs = nn.ModuleList(
            SGFormerGraphConvLayer(
                int(hidden_dim),
                int(hidden_dim),
                use_weight=bool(use_weight),
                use_init=bool(use_init),
            )
            for _ in range(int(num_layers))
        )

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: Tensor, edge_index: Adj) -> Tensor:
        x = self.input_proj(x)
        x = self.norms[0](x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        initial = x
        previous = x

        for idx, conv in enumerate(self.convs):
            x = conv(previous, edge_index, initial)
            x = self.norms[idx + 1](x)
            if self.use_act:
                x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_residual:
                x = x + previous
            previous = x
        return previous


class SGFormerNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        graph_weight: float,
        trans_num_layers: int,
        trans_num_heads: int,
        trans_dropout: float,
        gnn_num_layers: int,
        gnn_dropout: float,
        gnn_use_init: bool,
        aggregate: str,
        use_graph: bool,
    ) -> None:
        super().__init__()
        self.use_graph = bool(use_graph)
        self.graph_weight = float(graph_weight)
        self.aggregate = _canonicalize_aggregate(aggregate)
        self.trans_conv = SGFormerTransConv(
            in_dim=int(in_dim),
            hidden_dim=int(hidden_dim),
            num_layers=int(trans_num_layers),
            num_heads=int(trans_num_heads),
            dropout=float(trans_dropout),
            use_residual=True,
            use_weight=True,
            use_act=True,
        )
        self.graph_conv = SGFormerGraphConv(
            in_dim=int(in_dim),
            hidden_dim=int(hidden_dim),
            num_layers=int(gnn_num_layers),
            dropout=float(gnn_dropout),
            use_residual=True,
            use_weight=True,
            use_init=bool(gnn_use_init),
            use_act=True,
        )
        if self.aggregate == "add":
            self.output_proj = nn.Linear(int(hidden_dim), int(out_dim))
        else:
            self.output_proj = nn.Linear(2 * int(hidden_dim), int(out_dim))

    def reset_parameters(self) -> None:
        self.trans_conv.reset_parameters()
        self.graph_conv.reset_parameters()
        self.output_proj.reset_parameters()

    def forward(self, graph, features: Tensor) -> Tensor:
        x_trans = self.trans_conv(features)
        if self.use_graph:
            x_graph = self.graph_conv(features, graph.edge_index)
            if self.aggregate == "add":
                x = self.graph_weight * x_graph + (1.0 - self.graph_weight) * x_trans
            else:
                x = torch.cat((x_trans, x_graph), dim=-1)
        else:
            x = x_trans
        return self.output_proj(x)


class SGFormerMethod(NodeClassificationMethod):
    settings = SGFORMER_SETTINGS
    display_name = get_method_spec("sgformer").display_name
    method_family = get_method_spec("sgformer").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_sgformer_defaults(args)
        self.method_name = "sgformer"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return SGFormerNet(
            in_dim=in_dim,
            hidden_dim=int(getattr(args, "hidden_dim", 64)),
            out_dim=out_dim,
            graph_weight=float(getattr(args, "graph_weight", 0.5)),
            trans_num_layers=int(getattr(args, "sgformer_trans_num_layers", 1)),
            trans_num_heads=int(getattr(args, "sgformer_trans_num_heads", 1)),
            trans_dropout=float(getattr(args, "sgformer_trans_dropout", 0.0)),
            gnn_num_layers=int(getattr(args, "sgformer_gnn_num_layers", 2)),
            gnn_dropout=float(getattr(args, "sgformer_gnn_dropout", 0.0)),
            gnn_use_init=bool(getattr(args, "sgformer_gnn_use_init", False)),
            aggregate=str(getattr(args, "sgformer_aggregate", "add")),
            use_graph=bool(getattr(args, "sgformer_use_graph", True)),
        ).to(args.device)
