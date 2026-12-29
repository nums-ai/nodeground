"""Self-contained NodeFormer method.

This follows the official NodeFormer implementation: kernelized all-pair
message passing, optional Gumbel sampling during training, relational bias, and
edge regularization.
"""

from __future__ import annotations

from .settings import (
    NODEFORMER_SETTINGS,
)

from nodeground.models.registry import get_method_spec

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.utils import add_self_loops, degree, remove_self_loops

from nodeground.training.node_classification import NodeClassificationMethod

BIG_CONSTANT = 1e8


def apply_nodeformer_defaults(args: Any) -> Any:
    return NODEFORMER_SETTINGS.apply(args)


def _canonicalize_rb_trans(value: str) -> str:
    rb_trans = str(value).strip().lower()
    if rb_trans not in {"sigmoid", "identity"}:
        raise ValueError(f"Invalid nodeformer_rb_trans={value!r}. Use 'sigmoid' or 'identity'.")
    return rb_trans


def _seed_from_tensor(value: Tensor) -> int:
    seed = int(torch.ceil(torch.abs(value.detach().float().sum()) * BIG_CONSTANT).item())
    return int(seed % (2**31 - 1))


def create_projection_matrix(
    num_random_features: int,
    dim: int,
    *,
    seed: int = 0,
    scaling: int = 0,
) -> Tensor:
    num_random_features = int(num_random_features)
    dim = int(dim)
    if num_random_features <= 0:
        raise ValueError("nodeformer_m must be > 0.")
    if dim <= 0:
        raise ValueError("Projection dimension must be > 0.")

    generator = torch.Generator(device="cpu")
    blocks: list[Tensor] = []
    full_blocks = int(num_random_features / dim)
    current_seed = int(seed)
    for _ in range(full_blocks):
        generator.manual_seed(current_seed)
        q, _ = torch.linalg.qr(torch.randn((dim, dim), generator=generator))
        blocks.append(q.t())
        current_seed += 1

    remaining_rows = num_random_features - full_blocks * dim
    if remaining_rows > 0:
        generator.manual_seed(current_seed)
        q, _ = torch.linalg.qr(torch.randn((dim, dim), generator=generator))
        blocks.append(q.t()[:remaining_rows])

    final_matrix = torch.vstack(blocks)
    current_seed += 1
    generator.manual_seed(current_seed)
    if int(scaling) == 0:
        multiplier = torch.norm(torch.randn((num_random_features, dim), generator=generator), dim=1)
    elif int(scaling) == 1:
        multiplier = math.sqrt(float(dim)) * torch.ones(num_random_features)
    else:
        raise ValueError(f"Unsupported projection scaling={scaling!r}.")
    return torch.matmul(torch.diag(multiplier), final_matrix)


def softmax_kernel_transformation(
    data: Tensor,
    is_query: bool,
    projection_matrix: Tensor | None = None,
    numerical_stabilizer: float = 1e-6,
) -> Tensor:
    if projection_matrix is None:
        return F.softmax(data, dim=-1) + float(numerical_stabilizer)
    normalizer = 1.0 / math.sqrt(math.sqrt(float(data.shape[-1])))
    data = normalizer * data
    ratio = 1.0 / math.sqrt(float(projection_matrix.shape[0]))
    data_dash = torch.einsum("bnhd,md->bnhm", data, projection_matrix)
    diag_data = torch.square(data).sum(dim=-1, keepdim=True) / 2.0
    last_dim = len(data_dash.shape) - 1
    attention_dim = len(data_dash.shape) - 3
    if is_query:
        stabilizer = torch.max(data_dash, dim=last_dim, keepdim=True)[0]
    else:
        stabilizer = torch.max(
            torch.max(data_dash, dim=last_dim, keepdim=True)[0],
            dim=attention_dim,
            keepdim=True,
        )[0]
    return ratio * (torch.exp(data_dash - diag_data - stabilizer) + float(numerical_stabilizer))


def _numerator(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    key_value = torch.einsum("nbhm,nbhd->bhmd", key, value)
    return torch.einsum("nbhm,bhmd->nbhd", query, key_value)


def _denominator(query: Tensor, key: Tensor) -> Tensor:
    ones = torch.ones((key.shape[0],), dtype=query.dtype, device=query.device)
    key_sum = torch.einsum("nbhm,n->bhm", key, ones)
    return torch.einsum("nbhm,bhm->nbh", query, key_sum)


def _numerator_gumbel(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    key_value = torch.einsum("nbhkm,nbhd->bhkmd", key, value)
    return torch.einsum("nbhm,bhkmd->nbhkd", query, key_value)


def _denominator_gumbel(query: Tensor, key: Tensor) -> Tensor:
    ones = torch.ones((key.shape[0],), dtype=query.dtype, device=query.device)
    key_sum = torch.einsum("nbhkm,n->bhkm", key, ones)
    return torch.einsum("nbhm,bhkm->nbhk", query, key_sum)


def kernelized_softmax(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    kernel_transformation: Callable[[Tensor, bool, Tensor | None], Tensor],
    projection_matrix: Tensor | None,
    edge_index: Tensor,
    *,
    tau: float,
    return_weight: bool,
) -> tuple[Tensor, Tensor | None]:
    query = query / math.sqrt(float(tau))
    key = key / math.sqrt(float(tau))
    query_prime = kernel_transformation(query, True, projection_matrix).permute(1, 0, 2, 3)
    key_prime = kernel_transformation(key, False, projection_matrix).permute(1, 0, 2, 3)
    value = value.permute(1, 0, 2, 3)

    z_num = _numerator(query_prime, key_prime, value).permute(1, 0, 2, 3)
    z_den = _denominator(query_prime, key_prime).permute(1, 0, 2).unsqueeze(-1)
    z_output = z_num / z_den.clamp_min(1e-12)

    if not return_weight:
        return z_output, None

    start, end = edge_index
    query_end = query_prime[end]
    key_start = key_prime[start]
    edge_attn_num = torch.einsum("ebhm,ebhm->ebh", query_end, key_start).permute(1, 0, 2)
    edge_attn_den = _denominator(query_prime, key_prime)[end].permute(1, 0, 2)
    return z_output, edge_attn_num / edge_attn_den.clamp_min(1e-12)


def kernelized_gumbel_softmax(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    kernel_transformation: Callable[[Tensor, bool, Tensor | None], Tensor],
    projection_matrix: Tensor | None,
    edge_index: Tensor,
    *,
    num_samples: int,
    tau: float,
    return_weight: bool,
) -> tuple[Tensor, Tensor | None]:
    query = query / math.sqrt(float(tau))
    key = key / math.sqrt(float(tau))
    query_prime = kernel_transformation(query, True, projection_matrix).permute(1, 0, 2, 3)
    key_prime = kernel_transformation(key, False, projection_matrix).permute(1, 0, 2, 3)
    value = value.permute(1, 0, 2, 3)

    gumbels = (
        -torch.empty(
            key_prime.shape[:-1] + (int(num_samples),),
            device=query.device,
            memory_format=torch.legacy_contiguous_format,
        )
        .exponential_()
        .log()
    )
    gumbels = gumbels / float(tau)
    key_gumbel = key_prime.unsqueeze(3) * gumbels.exp().unsqueeze(4)

    z_num = _numerator_gumbel(query_prime, key_gumbel, value).permute(1, 0, 2, 3, 4)
    z_den = _denominator_gumbel(query_prime, key_gumbel).permute(1, 0, 2, 3).unsqueeze(-1)
    z_output = torch.mean(z_num / z_den.clamp_min(1e-12), dim=3)

    if not return_weight:
        return z_output, None

    start, end = edge_index
    query_end = query_prime[end]
    key_start = key_prime[start]
    edge_attn_num = torch.einsum("ebhm,ebhm->ebh", query_end, key_start).permute(1, 0, 2)
    edge_attn_den = _denominator(query_prime, key_prime)[end].permute(1, 0, 2)
    return z_output, edge_attn_num / edge_attn_den.clamp_min(1e-12)


def add_conv_relational_bias(
    x: Tensor,
    edge_index: Tensor,
    bias: Tensor,
    *,
    transform: str,
) -> Tensor:
    row, col = edge_index
    num_nodes = int(x.shape[1])
    degree_in = degree(col, num_nodes, dtype=x.dtype)
    degree_out = degree(row, num_nodes, dtype=x.dtype)
    norm_in = degree_in[col].clamp_min(1.0).pow(-0.5)
    norm_out = degree_out[row].clamp_min(1.0).pow(-0.5)

    outputs = []
    for head_idx in range(int(x.shape[2])):
        if transform == "sigmoid":
            head_bias = torch.sigmoid(bias[head_idx])
        elif transform == "identity":
            head_bias = bias[head_idx]
        else:
            raise NotImplementedError(f"Unsupported relational-bias transform {transform!r}.")
        values = torch.nan_to_num(head_bias * norm_in * norm_out, nan=0.0, posinf=0.0, neginf=0.0)
        adj = torch.sparse_coo_tensor(
            torch.stack((col, row)), values, (num_nodes, num_nodes)
        ).coalesce()
        features = x[:, :, head_idx]
        # Native COO multiplication also supports gradients of the learned bias.
        # Flatten batch/features because torch.sparse.mm takes a 2D dense input.
        flat = features.permute(1, 0, 2).reshape(num_nodes, -1)
        product = torch.sparse.mm(adj, flat)
        outputs.append(
            product.reshape(num_nodes, features.shape[0], features.shape[2]).permute(1, 0, 2)
        )
    return torch.stack(outputs, dim=2)


def _edge_index_power(edge_index: Tensor, base_edge_index: Tensor, num_nodes: int) -> Tensor:
    values_i = torch.ones((edge_index.shape[1],), dtype=torch.float32, device=edge_index.device)
    values_base = torch.ones(
        (base_edge_index.shape[1],), dtype=torch.float32, device=base_edge_index.device
    )
    adj_i = torch.sparse_coo_tensor(
        edge_index, values_i, (num_nodes, num_nodes), device=edge_index.device
    ).coalesce()
    adj_base = torch.sparse_coo_tensor(
        base_edge_index,
        values_base,
        (num_nodes, num_nodes),
        device=base_edge_index.device,
    ).coalesce()
    product = torch.sparse.mm(adj_i, adj_base).coalesce()
    return product.indices()


def _build_adjs(edge_index: Tensor, *, num_nodes: int, rb_order: int) -> list[Tensor]:
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=int(num_nodes))
    edge_index = edge_index.to(torch.long)
    adjs = [edge_index]
    for _ in range(max(0, int(rb_order) - 1)):
        adjs.append(_edge_index_power(adjs[-1], edge_index, int(num_nodes)))
    return adjs


class NodeFormerConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_heads: int,
        kernel_transformation: Callable[[Tensor, bool, Tensor | None], Tensor],
        num_random_features: int,
        use_gumbel: bool,
        num_gumbel_samples: int,
        rb_order: int,
        rb_trans: str,
        use_edge_loss: bool,
    ) -> None:
        super().__init__()
        self.Wk = nn.Linear(int(in_channels), int(out_channels) * int(num_heads))
        self.Wq = nn.Linear(int(in_channels), int(out_channels) * int(num_heads))
        self.Wv = nn.Linear(int(in_channels), int(out_channels) * int(num_heads))
        self.Wo = nn.Linear(int(out_channels) * int(num_heads), int(out_channels))
        self.out_channels = int(out_channels)
        self.num_heads = int(num_heads)
        self.kernel_transformation = kernel_transformation
        self.num_random_features = int(num_random_features)
        self.use_gumbel = bool(use_gumbel)
        self.num_gumbel_samples = int(num_gumbel_samples)
        self.rb_order = int(rb_order)
        self.rb_trans = _canonicalize_rb_trans(rb_trans)
        self.use_edge_loss = bool(use_edge_loss)
        if self.rb_order >= 1:
            self.b = nn.Parameter(torch.empty(self.rb_order, self.num_heads))
        else:
            self.register_parameter("b", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.Wk.reset_parameters()
        self.Wq.reset_parameters()
        self.Wv.reset_parameters()
        self.Wo.reset_parameters()
        if self.b is not None:
            if self.rb_trans == "sigmoid":
                nn.init.constant_(self.b, 0.1)
            else:
                nn.init.constant_(self.b, 1.0)

    def forward(self, z: Tensor, adjs: list[Tensor], tau: float) -> tuple[Tensor, Tensor | None]:
        _, num_nodes = z.size(0), z.size(1)
        query = self.Wq(z).reshape(-1, num_nodes, self.num_heads, self.out_channels)
        key = self.Wk(z).reshape(-1, num_nodes, self.num_heads, self.out_channels)
        value = self.Wv(z).reshape(-1, num_nodes, self.num_heads, self.out_channels)
        projection_matrix = create_projection_matrix(
            self.num_random_features,
            int(query.shape[-1]),
            seed=_seed_from_tensor(query),
        ).to(device=query.device, dtype=query.dtype)

        if self.use_gumbel and self.training:
            z_next, weight = kernelized_gumbel_softmax(
                query,
                key,
                value,
                self.kernel_transformation,
                projection_matrix,
                adjs[0],
                num_samples=self.num_gumbel_samples,
                tau=float(tau),
                return_weight=self.use_edge_loss,
            )
        else:
            z_next, weight = kernelized_softmax(
                query,
                key,
                value,
                self.kernel_transformation,
                projection_matrix,
                adjs[0],
                tau=float(tau),
                return_weight=self.use_edge_loss,
            )

        for idx in range(self.rb_order):
            z_next = z_next + add_conv_relational_bias(
                value,
                adjs[idx],
                self.b[idx],
                transform=self.rb_trans,
            )
        z_next = self.Wo(z_next.flatten(-2, -1))

        if not self.use_edge_loss or weight is None:
            return z_next, None

        _, col = adjs[0]
        degree_in = degree(col, num_nodes, dtype=query.dtype).clamp_min(1.0)
        degree_norm = (1.0 / degree_in[col]).reshape(1, -1, 1).repeat(1, 1, weight.shape[-1])
        safe_weight = weight.clamp_min(1e-12)
        link_loss = torch.mean(torch.log(safe_weight) * degree_norm)
        return z_next, link_loss


class NodeFormerNet(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        num_random_features: int,
        use_gumbel: bool,
        use_residual: bool,
        use_layernorm: bool,
        use_act: bool,
        use_jk: bool,
        num_gumbel_samples: int,
        tau: float,
        lamda: float,
        rb_order: int,
        rb_trans: str,
        use_edge_loss: bool = True,
    ) -> None:
        super().__init__()
        if int(num_layers) < 1:
            raise ValueError("nodeformer_num_layers must be >= 1.")
        if int(num_heads) < 1:
            raise ValueError("nodeformer_num_heads must be >= 1.")
        self.dropout = float(dropout)
        self.tau = float(tau)
        self.lamda = float(lamda)
        self.rb_order = int(rb_order)
        self.use_residual = bool(use_residual)
        self.use_layernorm = bool(use_layernorm)
        self.use_act = bool(use_act)
        self.use_jk = bool(use_jk)
        self.use_edge_loss = bool(use_edge_loss)
        self.activation = F.elu
        self.input_proj = nn.Linear(int(in_dim), int(hidden_dim))
        self.norms = nn.ModuleList(
            nn.LayerNorm(int(hidden_dim)) for _ in range(int(num_layers) + 1)
        )
        self.convs = nn.ModuleList(
            NodeFormerConv(
                int(hidden_dim),
                int(hidden_dim),
                num_heads=int(num_heads),
                kernel_transformation=softmax_kernel_transformation,
                num_random_features=int(num_random_features),
                use_gumbel=bool(use_gumbel),
                num_gumbel_samples=int(num_gumbel_samples),
                rb_order=int(rb_order),
                rb_trans=str(rb_trans),
                use_edge_loss=bool(use_edge_loss),
            )
            for _ in range(int(num_layers))
        )
        output_in_dim = int(hidden_dim) * (int(num_layers) + 1) if self.use_jk else int(hidden_dim)
        self.output_proj = nn.Linear(output_in_dim, int(out_dim))
        self._cached_adjs: list[Tensor] | None = None

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        self.output_proj.reset_parameters()

    def prepare_model(self, graph) -> None:
        edge_index = getattr(graph, "edge_index", None)
        if not isinstance(edge_index, Tensor):
            raise RuntimeError("NodeFormer requires graph.edge_index.")
        num_nodes = int(getattr(graph, "num_nodes", 0) or graph.x.size(0))
        self._cached_adjs = _build_adjs(
            edge_index, num_nodes=num_nodes, rb_order=max(1, self.rb_order)
        )

    def forward(self, graph, features: Tensor) -> tuple[Tensor, Tensor]:
        adjs = self._cached_adjs
        if adjs is None:
            num_nodes = int(getattr(graph, "num_nodes", 0) or features.size(0))
            adjs = _build_adjs(
                graph.edge_index, num_nodes=num_nodes, rb_order=max(1, self.rb_order)
            )
            self._cached_adjs = adjs
        adjs = [adj.to(features.device) for adj in adjs]

        x = features.unsqueeze(0)
        states: list[Tensor] = []
        link_losses: list[Tensor] = []
        z = self.input_proj(x)
        if self.use_layernorm:
            z = self.norms[0](z)
        z = self.activation(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        states.append(z)

        for idx, conv in enumerate(self.convs):
            z_next, link_loss = conv(z, adjs, self.tau)
            z = z_next
            if link_loss is not None:
                link_losses.append(link_loss)
            if self.use_residual:
                z = z + states[idx]
            if self.use_layernorm:
                z = self.norms[idx + 1](z)
            if self.use_act:
                z = self.activation(z)
            z = F.dropout(z, p=self.dropout, training=self.training)
            states.append(z)

        if self.use_jk:
            z = torch.cat(states, dim=-1)
        logits = self.output_proj(z).squeeze(0)

        if self.use_edge_loss and link_losses:
            aux_loss = -self.lamda * torch.stack(link_losses).mean()
        else:
            aux_loss = logits.sum() * 0.0
        return logits, aux_loss


class NodeFormerMethod(NodeClassificationMethod):
    settings = NODEFORMER_SETTINGS
    display_name = get_method_spec("nodeformer").display_name
    method_family = get_method_spec("nodeformer").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_nodeformer_defaults(args)
        self.method_name = "nodeformer"

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> nn.Module:
        return NodeFormerNet(
            in_dim=int(in_dim),
            hidden_dim=int(getattr(args, "hidden_dim", 32)),
            out_dim=int(out_dim),
            num_layers=int(getattr(args, "nodeformer_num_layers", 2)),
            num_heads=int(getattr(args, "nodeformer_num_heads", 4)),
            dropout=float(getattr(args, "nodeformer_dropout", 0.0)),
            num_random_features=int(getattr(args, "nodeformer_m", 30)),
            use_gumbel=bool(getattr(args, "nodeformer_use_gumbel", True)),
            use_residual=bool(getattr(args, "nodeformer_use_residual", True)),
            use_layernorm=bool(getattr(args, "nodeformer_use_layernorm", True)),
            use_act=bool(getattr(args, "nodeformer_use_act", False)),
            use_jk=bool(getattr(args, "nodeformer_use_jk", False)),
            num_gumbel_samples=int(getattr(args, "nodeformer_k", 10)),
            tau=float(getattr(args, "nodeformer_tau", 0.25)),
            lamda=float(getattr(args, "nodeformer_lamda", 1.0)),
            rb_order=int(getattr(args, "nodeformer_rb_order", 2)),
            rb_trans=str(getattr(args, "nodeformer_rb_trans", "sigmoid")),
        ).to(args.device)
