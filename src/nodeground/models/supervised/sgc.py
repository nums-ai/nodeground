"""Self-contained SGC method."""

from __future__ import annotations

from .settings import (
    SGC_SETTINGS,
)

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Parameter
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.nn.inits import zeros
from torch_geometric.typing import Adj, OptTensor

from nodeground.training.node_classification import (
    NodeClassificationMethod,
)


def apply_sgc_defaults(args: Any) -> Any:
    return SGC_SETTINGS.apply(args)


class SGCNet(torch.nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        feat_drop: float,
        sgc_k: int,
    ) -> None:
        super().__init__()
        self.feat_drop = float(feat_drop)
        self.conv = TransformFirstSGConv(
            in_dim,
            out_dim,
            K=int(sgc_k),
        )

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        x = F.dropout(features, p=self.feat_drop, training=self.training)
        return self.conv(x, graph.edge_index)


class TransformFirstSGConv(MessagePassing):
    """SGC propagation after projecting features to the output dimension."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        K: int = 1,
        add_self_loops: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__(aggr="add")
        if int(K) < 0:
            raise ValueError(f"SGC propagation depth K must be non-negative, got {K}.")

        self.K = int(K)
        self.add_self_loops = bool(add_self_loops)
        self.lin = Linear(int(in_channels), int(out_channels), bias=False)
        if bias:
            self.bias = Parameter(torch.empty(int(out_channels)))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.lin.reset_parameters()
        zeros(self.bias)

    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: OptTensor = None,
    ) -> Tensor:
        x = self.lin(x)
        if self.K > 0:
            if isinstance(edge_index, Tensor):
                edge_index, edge_weight = gcn_norm(
                    edge_index,
                    edge_weight,
                    x.size(self.node_dim),
                    False,
                    self.add_self_loops,
                    self.flow,
                    dtype=x.dtype,
                )
            else:
                edge_index = gcn_norm(
                    edge_index,
                    edge_weight,
                    x.size(self.node_dim),
                    False,
                    self.add_self_loops,
                    self.flow,
                    dtype=x.dtype,
                )

            for _ in range(self.K):
                x = self.propagate(edge_index, x=x, edge_weight=edge_weight)

        if self.bias is not None:
            x = x + self.bias
        return x

    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        if edge_weight is None:
            return x_j
        return edge_weight.view(-1, 1) * x_j


class SGCMethod(NodeClassificationMethod):
    settings = SGC_SETTINGS
    display_name = get_method_spec("sgc").display_name
    method_family = get_method_spec("sgc").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_sgc_defaults(args)
        self.method_name = "sgc"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return SGCNet(
            in_dim=in_dim,
            out_dim=out_dim,
            feat_drop=float(getattr(args, "feat_drop", 0.0)),
            sgc_k=int(getattr(args, "sgc_k", 2)),
        ).to(args.device)
