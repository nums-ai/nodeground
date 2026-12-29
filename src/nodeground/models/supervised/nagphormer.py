# Adapted from model.py and lr.py in JHL-HUST/NAGphormer (Apache-2.0).
# https://github.com/JHL-HUST/NAGphormer/tree/dd709f935d42796adfec74a40443e316626f5433
# NodeGround modified the model to return raw logits and handle zero-hop inputs.
# The learning rate schedule now clamps the warmup and total step counts.

"""Self-contained NAGphormer method.

This follows the official NAGphormer design: Laplacian positional features,
Hop2Token neighborhood aggregation, Transformer encoding over hop tokens, and
attention-based hop readout.
"""

from __future__ import annotations

from .settings import (
    NAGPHORMER_DEFAULTS,
    NAGPHORMER_HP_SEARCH_SPACE,
    NAGPHORMER_SETTINGS,
)

from nodeground.runtime.types import count_model_parameters

from nodeground.models.registry import get_method_spec

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from fastprogress import progress_bar
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import remove_self_loops

from nodeground.runtime.resources import ResourceMetrics, add_resource_metrics
from nodeground.models import ModelData, ModelContext, Predictions
from nodeground.training.node_classification import NodeClassificationMethod
from nodeground.training.node_classification.fit import _assert_finite_metric_payload, _assert_finite_scalar, _assert_finite_tensor
from nodeground.runtime.metrics import (
    _build_metric_payload,
    _selection_value,
    compute_supervised_loss,
    predict_node_labels_from_logits,
)
from nodeground.data.spec import DatasetSpec


def apply_nagphormer_defaults(args: Any) -> Any:
    NAGPHORMER_SETTINGS.apply_defaults(args)
    args.hp_search_space = NAGPHORMER_SETTINGS.resolve_search_space(args)
    return args


def _init_params(module: nn.Module, n_layers: int) -> None:
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02 / math.sqrt(max(1, int(n_layers))))
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)


class PolynomialDecayLR(torch.optim.lr_scheduler._LRScheduler):
    """Official NAGphormer warmup plus polynomial decay schedule."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_updates: int,
        tot_updates: int,
        lr: float,
        end_lr: float,
        power: float = 1.0,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_updates = max(0, int(warmup_updates))
        self.tot_updates = max(1, int(tot_updates))
        self.lr = float(lr)
        self.end_lr = float(end_lr)
        self.power = float(power)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        if self.warmup_updates > 0 and self._step_count <= self.warmup_updates:
            lr = (self._step_count / float(self.warmup_updates)) * self.lr
        elif self._step_count >= self.tot_updates:
            lr = self.end_lr
        else:
            warmup = self.warmup_updates
            lr_range = self.lr - self.end_lr
            denom = max(1, self.tot_updates - warmup)
            pct_remaining = 1.0 - (self._step_count - warmup) / float(denom)
            lr = lr_range * pct_remaining**self.power + self.end_lr
        return [float(lr) for _ in self.optimizer.param_groups]


class NagphormerFeedForward(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(int(hidden_size), int(ffn_size))
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(int(ffn_size), int(hidden_size))

    def forward(self, x: Tensor) -> Tensor:
        return self.layer2(self.gelu(self.layer1(x)))


class NagphormerMultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, attention_dropout_rate: float, num_heads: int) -> None:
        super().__init__()
        hidden_size = int(hidden_size)
        num_heads = int(num_heads)
        if num_heads < 1:
            raise ValueError("nagphormer_num_heads must be >= 1.")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by nagphormer_num_heads.")
        self.num_heads = num_heads
        self.att_size = hidden_size // num_heads
        self.scale = self.att_size**-0.5
        self.linear_q = nn.Linear(hidden_size, num_heads * self.att_size)
        self.linear_k = nn.Linear(hidden_size, num_heads * self.att_size)
        self.linear_v = nn.Linear(hidden_size, num_heads * self.att_size)
        self.att_dropout = nn.Dropout(float(attention_dropout_rate))
        self.output_layer = nn.Linear(num_heads * self.att_size, hidden_size)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, attn_bias: Tensor | None = None) -> Tensor:
        orig_q_size = q.size()
        batch_size = int(q.size(0))
        q = self.linear_q(q).view(batch_size, -1, self.num_heads, self.att_size)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, self.att_size)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, self.att_size)

        q = q.transpose(1, 2) * self.scale
        k = k.transpose(1, 2).transpose(2, 3)
        v = v.transpose(1, 2)
        x = torch.matmul(q, k)
        if attn_bias is not None:
            x = x + attn_bias
        x = torch.softmax(x, dim=3)
        x = self.att_dropout(x)
        x = x.matmul(v)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.att_size)
        x = self.output_layer(x)
        if x.size() != orig_q_size:
            raise RuntimeError(
                f"NAGphormer attention shape mismatch: {tuple(x.size())} vs {tuple(orig_q_size)}"
            )
        return x


class NagphormerEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_size: int,
        dropout_rate: float,
        attention_dropout_rate: float,
        num_heads: int,
    ) -> None:
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(int(hidden_size))
        self.self_attention = NagphormerMultiHeadAttention(
            int(hidden_size),
            float(attention_dropout_rate),
            int(num_heads),
        )
        self.self_attention_dropout = nn.Dropout(float(dropout_rate))
        self.ffn_norm = nn.LayerNorm(int(hidden_size))
        self.ffn = NagphormerFeedForward(int(hidden_size), int(ffn_size))
        self.ffn_dropout = nn.Dropout(float(dropout_rate))

    def forward(self, x: Tensor, attn_bias: Tensor | None = None) -> Tensor:
        y = self.self_attention_norm(x)
        y = self.self_attention(y, y, y, attn_bias)
        x = x + self.self_attention_dropout(y)
        y = self.ffn_norm(x)
        y = self.ffn(y)
        return x + self.ffn_dropout(y)


class NagphormerNet(nn.Module):
    def __init__(
        self,
        *,
        hops: int,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        attention_dropout: float,
    ) -> None:
        super().__init__()
        hops = int(hops)
        hidden_dim = int(hidden_dim)
        num_layers = int(num_layers)
        if hops < 0:
            raise ValueError("nagphormer_hops must be >= 0.")
        if num_layers < 1:
            raise ValueError("nagphormer_num_layers must be >= 1.")
        self.seq_len = hops + 1
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_proj = nn.Linear(int(in_dim), hidden_dim)
        self.layers = nn.ModuleList(
            NagphormerEncoderLayer(
                hidden_dim,
                2 * hidden_dim,
                float(dropout),
                float(attention_dropout),
                int(num_heads),
            )
            for _ in range(num_layers)
        )
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attn_layer = nn.Linear(2 * hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim // 2, int(out_dim))
        self.scaling = nn.Parameter(torch.ones(1) * 0.5)
        self.apply(lambda module: _init_params(module, n_layers=num_layers))

    def forward(self, graph, features: Tensor) -> Tensor:
        del graph
        if features.dim() != 3:
            raise RuntimeError(
                f"NAGphormer expects [N, hops + 1, F] input, got {tuple(features.shape)}."
            )
        if int(features.size(1)) != int(self.seq_len):
            raise RuntimeError(
                f"NAGphormer expected {int(self.seq_len)} hop tokens, got {int(features.size(1))}."
            )
        tensor = self.input_proj(features)
        for enc_layer in self.layers:
            tensor = enc_layer(tensor)
        output = self.final_ln(tensor)

        if int(output.size(1)) == 1:
            output = output[:, 0, :]
        else:
            node_tensor = output[:, :1, :]
            neighbor_tensor = output[:, 1:, :]
            target = node_tensor.repeat(1, int(neighbor_tensor.size(1)), 1)
            layer_atten = self.attn_layer(torch.cat((target, neighbor_tensor), dim=2))
            layer_atten = F.softmax(layer_atten, dim=1)
            neighbor_tensor = torch.sum(neighbor_tensor * layer_atten, dim=1, keepdim=True)
            output = (node_tensor + neighbor_tensor).squeeze(1)

        return self.classifier(torch.relu(self.out_proj(output)))


def _normalized_laplacian_pe(
    edge_index: Tensor, *, num_nodes: int, pe_dim: int, device: torch.device
) -> Tensor:
    pe_dim = int(pe_dim)
    num_nodes = int(num_nodes)
    if pe_dim <= 0:
        return torch.empty((num_nodes, 0), dtype=torch.float32, device=device)
    if num_nodes <= 1:
        return torch.zeros((num_nodes, pe_dim), dtype=torch.float32, device=device)

    try:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
    except Exception as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("NAGphormer Laplacian PE requires scipy.") from exc

    edge_index_cpu, _ = remove_self_loops(edge_index.detach().cpu().long())
    if edge_index_cpu.numel() == 0:
        adj = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32)
    else:
        rows = edge_index_cpu[0].numpy()
        cols = edge_index_cpu[1].numpy()
        values = np.ones(rows.shape[0], dtype=np.float32)
        adj = sp.coo_matrix((values, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float32)
        adj = adj.maximum(adj.transpose()).tocsr()
        adj.setdiag(0)
        adj.eliminate_zeros()

    degree = np.asarray(adj.sum(axis=1)).reshape(-1)
    deg_inv_sqrt = np.zeros_like(degree, dtype=np.float32)
    valid = degree > 0
    deg_inv_sqrt[valid] = np.power(degree[valid], -0.5)
    norm = sp.diags(deg_inv_sqrt, format="csr")
    lap = sp.eye(num_nodes, dtype=np.float32, format="csr") - norm.dot(adj).dot(norm)

    if num_nodes <= max(64, pe_dim + 1):
        eigvals, eigvecs = np.linalg.eigh(lap.toarray())
    else:
        eig_count = min(pe_dim + 1, num_nodes - 1)
        eigvals, eigvecs = spla.eigsh(lap, k=eig_count, which="SM", tol=1e-2)
    order = np.argsort(eigvals)
    eigvecs = np.asarray(eigvecs[:, order], dtype=np.float32)
    pe = eigvecs[:, 1 : pe_dim + 1]
    if pe.shape[1] < pe_dim:
        pe = np.pad(pe, ((0, 0), (0, pe_dim - pe.shape[1])), mode="constant")

    pe_tensor = torch.from_numpy(pe[:, :pe_dim]).to(dtype=torch.float32)
    if pe_tensor.numel() > 0:
        max_abs_index = torch.argmax(torch.abs(pe_tensor), dim=0)
        col_index = torch.arange(pe_tensor.size(1))
        signs = torch.sign(pe_tensor[max_abs_index, col_index])
        signs[signs == 0] = 1.0
        pe_tensor = pe_tensor * signs
    return pe_tensor.to(device=device)


def _propagate_normalized(edge_index: Tensor, edge_weight: Tensor, x: Tensor) -> Tensor:
    out = torch.zeros_like(x)
    src = edge_index[0]
    dst = edge_index[1]
    messages = x.index_select(0, src) * edge_weight.view(-1, 1)
    out.index_add_(0, dst, messages)
    return out


def build_hop2token_input(
    graph: Data,
    *,
    hops: int,
    pe_dim: int,
) -> Tensor:
    if getattr(graph, "x", None) is None:
        raise RuntimeError("NAGphormer requires node features.")
    if getattr(graph, "edge_index", None) is None:
        raise RuntimeError("NAGphormer requires edge_index.")
    if int(hops) < 0:
        raise ValueError("nagphormer_hops must be >= 0.")

    x = graph.x.to(torch.float32)
    num_nodes = int(getattr(graph, "num_nodes", x.size(0)) or x.size(0))
    if int(pe_dim) > 0:
        pe = _normalized_laplacian_pe(
            graph.edge_index,
            num_nodes=num_nodes,
            pe_dim=int(pe_dim),
            device=x.device,
        )
        x = torch.cat((x, pe.to(dtype=x.dtype)), dim=1)

    base_edge_index, _ = remove_self_loops(graph.edge_index.long())
    edge_index, edge_weight = gcn_norm(
        base_edge_index,
        edge_weight=None,
        num_nodes=num_nodes,
        improved=False,
        add_self_loops=True,
        flow="source_to_target",
        dtype=x.dtype,
    )
    edge_index = edge_index.to(device=x.device)
    edge_weight = edge_weight.to(device=x.device, dtype=x.dtype)

    tokens = [x]
    propagated = x
    for _ in range(int(hops)):
        propagated = _propagate_normalized(edge_index, edge_weight, propagated)
        tokens.append(propagated)
    return torch.stack(tokens, dim=1).detach()


def _indices_from_mask(mask: Tensor | None, labels: Tensor) -> Tensor:
    labels_flat = labels.view(-1)
    valid_mask = labels_flat >= 0
    if mask is None:
        return valid_mask.nonzero(as_tuple=False).view(-1).detach().cpu().long()

    mask = mask.to(device=labels_flat.device)
    if mask.dtype == torch.bool:
        return (mask.view(-1) & valid_mask).nonzero(as_tuple=False).view(-1).detach().cpu().long()

    indices = mask.view(-1).to(torch.long)
    indices = indices[(indices >= 0) & (indices < int(labels_flat.numel()))]
    if indices.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    indices = indices[valid_mask[indices]]
    return indices.detach().cpu().long()


class NAGphormerMethod(NodeClassificationMethod):
    settings = NAGPHORMER_SETTINGS
    display_name = get_method_spec("nagphormer").display_name
    method_family = get_method_spec("nagphormer").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        self.args = apply_nagphormer_defaults(args)
        self.method_name = "nagphormer"
        self._hop_cache_key: tuple[int, int, str, int, int] | None = None
        self._hop_cache_tensor: Tensor | None = None

    def validate_predictor_input(self, predictor_input: Tensor) -> None:
        if not isinstance(predictor_input, torch.Tensor) or predictor_input.dim() != 3:
            raise RuntimeError(
                f"{self.method_name} must provide a 3D Hop2Token predictor input tensor."
            )
        if int(predictor_input.size(1)) < 1:
            raise RuntimeError("NAGphormer predictor input must include at least the 0-hop token.")

    def predictor_input_feature_dim(self, predictor_input: Tensor) -> int:
        self.validate_predictor_input(predictor_input)
        return int(predictor_input.size(-1))

    def _build_predictor_input_for_args(self, graph: Data, args) -> Tensor:
        hops = int(getattr(args, "nagphormer_hops", NAGPHORMER_DEFAULTS["nagphormer_hops"]))
        pe_dim = int(getattr(args, "nagphormer_pe_dim", NAGPHORMER_DEFAULTS["nagphormer_pe_dim"]))
        x = getattr(graph, "x", None)
        edge_index = getattr(graph, "edge_index", None)
        if not isinstance(x, torch.Tensor) or not isinstance(edge_index, torch.Tensor):
            raise RuntimeError("NAGphormer requires graph.x and graph.edge_index tensors.")
        cache_key = (id(graph), int(pe_dim), str(x.device), int(x.size(1)), int(edge_index.numel()))
        if self._hop_cache_key == cache_key and self._hop_cache_tensor is not None:
            if int(self._hop_cache_tensor.size(1)) >= hops + 1:
                return self._hop_cache_tensor[:, : hops + 1, :].detach()

        predictor_input = build_hop2token_input(graph, hops=hops, pe_dim=pe_dim)
        self._hop_cache_key = cache_key
        self._hop_cache_tensor = predictor_input
        return predictor_input

    def build_predictor_input(
        self,
        graph: Data,
        dataset_spec: DatasetSpec,
        context: ModelContext,
    ) -> Tensor:
        if str(dataset_spec.family) != "graph":
            raise ValueError("NAGphormer currently supports graph datasets only.")
        return self._build_predictor_input_for_args(graph, context.args)

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        return NagphormerNet(
            hops=int(getattr(args, "nagphormer_hops", NAGPHORMER_DEFAULTS["nagphormer_hops"])),
            in_dim=int(in_dim),
            out_dim=int(out_dim),
            hidden_dim=int(getattr(args, "hidden_dim", NAGPHORMER_DEFAULTS["hidden_dim"])),
            num_layers=int(
                getattr(args, "nagphormer_num_layers", NAGPHORMER_DEFAULTS["nagphormer_num_layers"])
            ),
            num_heads=int(
                getattr(args, "nagphormer_num_heads", NAGPHORMER_DEFAULTS["nagphormer_num_heads"])
            ),
            dropout=float(
                getattr(args, "nagphormer_dropout", NAGPHORMER_DEFAULTS["nagphormer_dropout"])
            ),
            attention_dropout=float(
                getattr(
                    args,
                    "nagphormer_attention_dropout",
                    NAGPHORMER_DEFAULTS["nagphormer_attention_dropout"],
                )
            ),
        ).to(args.device)

    def build_optimizer(self, predictor: torch.nn.Module, args):
        return torch.optim.AdamW(
            predictor.parameters(),
            lr=float(getattr(args, "predictor_lr", NAGPHORMER_DEFAULTS["predictor_lr"])),
            weight_decay=float(
                getattr(
                    args, "predictor_weight_decay", NAGPHORMER_DEFAULTS["predictor_weight_decay"]
                )
            ),
        )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer, args) -> PolynomialDecayLR:
        return PolynomialDecayLR(
            optimizer,
            warmup_updates=int(
                getattr(
                    args,
                    "nagphormer_warmup_updates",
                    NAGPHORMER_DEFAULTS["nagphormer_warmup_updates"],
                )
            ),
            tot_updates=int(
                getattr(
                    args, "nagphormer_tot_updates", NAGPHORMER_DEFAULTS["nagphormer_tot_updates"]
                )
            ),
            lr=float(getattr(args, "predictor_lr", NAGPHORMER_DEFAULTS["predictor_lr"])),
            end_lr=float(
                getattr(args, "nagphormer_end_lr", NAGPHORMER_DEFAULTS["nagphormer_end_lr"])
            ),
            power=1.0,
        )

    def _predict_logits_in_batches(
        self, predictor: nn.Module, predictor_input: Tensor, *, batch_size: int, device
    ) -> Tensor:
        outputs: list[Tensor] = []
        num_nodes = int(predictor_input.size(0))
        for start in range(0, num_nodes, max(1, int(batch_size))):
            stop = min(start + max(1, int(batch_size)), num_nodes)
            batch_input = predictor_input[start:stop].to(device)
            logits, _ = self._extract_logits_and_aux_loss(predictor(None, batch_input))
            outputs.append(logits)
        if not outputs:
            raise RuntimeError("NAGphormer prediction received an empty predictor input.")
        return torch.cat(outputs, dim=0)

    def _evaluate_predictor(
        self,
        predictor: nn.Module,
        predictor_input: Tensor,
        *,
        task_type: str,
        batch_size: int,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        logits = self._predict_logits_in_batches(
            predictor,
            predictor_input,
            batch_size=batch_size,
            device=predictor_input.device,
        )
        _assert_finite_tensor(logits, name="NAGphormer logits")
        predictions = predict_node_labels_from_logits(logits)
        metric_payload = self._context._evaluate_candidate(predictions, logits=logits, task_type=task_type)
        return predictions, logits, metric_payload

    def _fit_once(
        self,
        *,
        graph: Data,
        predictor_input: Tensor,
        args,
        task_type: str,
        show_progress: bool,
    ) -> dict[str, Any]:
        del predictor_input
        predictor_input = self._build_predictor_input_for_args(graph, args)
        self.validate_predictor_input(predictor_input)
        device = predictor_input.device
        labels = graph.y
        valid_labels = labels[labels >= 0]
        if valid_labels.numel() == 0:
            raise RuntimeError("NAGphormer cannot train without valid labels.")
        predictor = self.build_predictor(
            args=args,
            in_dim=self.predictor_input_feature_dim(predictor_input),
            out_dim=self._context.num_classes,
        )
        optimizer = self.build_optimizer(predictor, args)
        scheduler = self._build_scheduler(optimizer, args)
        batch_size = int(
            getattr(args, "nagphormer_batch_size", NAGPHORMER_DEFAULTS["nagphormer_batch_size"])
        )
        patience = int(
            getattr(args, "predictor_patience", NAGPHORMER_DEFAULTS["predictor_patience"])
        )
        max_epochs = int(
            getattr(args, "predictor_max_epochs", NAGPHORMER_DEFAULTS["predictor_max_epochs"])
        )
        train_idx = _indices_from_mask(getattr(graph, "train_mask", None), labels)
        if train_idx.numel() == 0:
            raise RuntimeError("NAGphormer training split has no valid labeled nodes.")

        best_state_dict: dict[str, Tensor] | None = None
        best_key = (float("-inf"), float("-inf"))
        best_metric_payload: dict[str, Any] | None = None
        no_improve = 0
        train_resource = ResourceMetrics()
        validation_resource = ResourceMetrics()
        epoch_iter = range(1, max_epochs + 1)
        if show_progress:
            epoch_iter = progress_bar(epoch_iter, leave=True)
            epoch_iter.comment = self.method_name

        for _epoch in epoch_iter:
            train_loader = DataLoader(train_idx, batch_size=max(1, batch_size), shuffle=True)

            def _train_epoch():
                predictor.train()
                total_loss = 0.0
                total_seen = 0
                for batch_idx_cpu in train_loader:
                    batch_idx = batch_idx_cpu.to(device=device, dtype=torch.long)
                    optimizer.zero_grad(set_to_none=True)
                    logits, aux_loss = self._extract_logits_and_aux_loss(
                        predictor(None, predictor_input.index_select(0, batch_idx))
                    )
                    loss = compute_supervised_loss(
                        logits,
                        labels.index_select(0, batch_idx),
                        task_type=task_type,
                        mask=None,
                    )
                    if aux_loss is not None:
                        loss = loss + aux_loss
                    _assert_finite_tensor(loss, name="NAGphormer train loss")
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    seen = int(batch_idx.numel())
                    total_loss += float(loss.detach().item()) * float(seen)
                    total_seen += seen
                if total_seen <= 0:
                    raise RuntimeError("NAGphormer training epoch saw no nodes.")
                return torch.tensor(
                    total_loss / float(total_seen), dtype=torch.float32, device=device
                )

            loss, train_metrics = self._measure(_train_epoch, device=device)
            train_resource = add_resource_metrics(train_resource, train_metrics)
            _assert_finite_scalar(float(loss.item()), name="NAGphormer train loss")

            def _val_eval_step():
                predictor.eval()
                with torch.no_grad():
                    _, _, metric_payload = self._evaluate_predictor(
                        predictor,
                        predictor_input,
                        task_type=task_type,
                        batch_size=batch_size,
                    )
                _assert_finite_metric_payload(metric_payload)
                return metric_payload

            metric_payload, val_metrics = self._measure(_val_eval_step, device=device)
            validation_resource = add_resource_metrics(validation_resource, val_metrics)
            val_score = _selection_value(metric_payload, split="val")
            _assert_finite_scalar(float(val_score), name=self.selection_metric_name(task_type))
            current_key = self.selection_key(metric_payload)
            if current_key > best_key:
                best_key = current_key
                best_metric_payload = dict(metric_payload)
                best_state_dict = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in predictor.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 1

            if show_progress:
                epoch_iter.comment = (
                    f"{self.method_name} | loss={float(loss.item()):.4f} | "
                    f"best_{self.selection_metric_name(task_type)}={-best_key[0]:.4f}"
                )
            if patience and no_improve >= patience:
                break

        if best_state_dict is None or best_metric_payload is None:
            raise RuntimeError("NAGphormer training did not produce a valid checkpoint.")
        predictor.load_state_dict(best_state_dict)

        def _final_eval_step():
            predictor.eval()
            with torch.no_grad():
                predictions, logits, metric_payload = self._evaluate_predictor(
                    predictor,
                    predictor_input,
                    task_type=task_type,
                    batch_size=batch_size,
                )
                return predictions.detach().cpu().clone(), logits.detach().cpu().clone(), metric_payload

        (best_predictions, best_metric_logits, best_metric_payload), final_eval_metrics = (
            self._measure(
                _final_eval_step,
                device=device,
            )
        )
        _assert_finite_metric_payload(best_metric_payload)
        num_parameters = count_model_parameters(predictor)
        predictor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "predictions": best_predictions,
            "metric_logits": best_metric_logits,
            "metrics": _build_metric_payload(best_metric_payload),
            "best_state_dict": best_state_dict,
            "num_parameters": int(num_parameters),
            "train_resource": train_resource.to_dict(),
            "validation_resource": validation_resource.to_dict(),
            "inference_resource": final_eval_metrics.to_dict(),
            "predictor_input": predictor_input.detach(),
        }

    def predict(
        self,
        data: ModelData,
        context: ModelContext,
    ) -> Predictions:
        graph = self._fit_state.get("graph")
        predictor_input = self._fit_state.get("predictor_input")
        selected_args = self._fit_state.get("selected_predictor_args")
        selected_state_dict = dict(
            self._fit_state.get("selected_predictor_state_dict", {}) or {}
        )
        labels = graph.y
        if not isinstance(graph, Data):
            raise RuntimeError("NAGphormer fit did not retain a prediction graph.")
        if not isinstance(predictor_input, torch.Tensor):
            raise RuntimeError("NAGphormer fit did not retain predictor inputs.")
        if selected_args is None or not selected_state_dict:
            raise RuntimeError("NAGphormer fit did not retain the selected predictor state.")
        if not isinstance(labels, torch.Tensor):
            raise RuntimeError("NAGphormer fit did not retain labels for predictor reconstruction.")
        predictor_input = predictor_input.to(context.device)
        self.validate_predictor_input(predictor_input)
        valid_labels = labels[labels >= 0]
        if valid_labels.numel() == 0:
            raise RuntimeError("NAGphormer cannot predict without valid labels.")
        predictor = self.build_predictor(
            args=selected_args,
            in_dim=self.predictor_input_feature_dim(predictor_input),
            out_dim=data.num_classes,
        ).to(context.device)
        predictor.load_state_dict(selected_state_dict)
        predictor.eval()
        batch_size = int(
            getattr(
                selected_args, "nagphormer_batch_size", NAGPHORMER_DEFAULTS["nagphormer_batch_size"]
            )
        )
        with torch.no_grad():
            logits = self._predict_logits_in_batches(
                predictor,
                predictor_input,
                batch_size=batch_size,
                device=context.device,
            )
            predictions = predict_node_labels_from_logits(logits).detach().cpu().clone()
            metric_logits = logits.detach().cpu().clone()
        num_parameters = count_model_parameters(predictor)
        predictor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Predictions(
            logits=metric_logits,
            predictions=predictions,
            num_parameters=int(num_parameters),
        )


__all__ = [
    "NAGPHORMER_DEFAULTS",
    "NAGPHORMER_HP_SEARCH_SPACE",
    "NAGphormerMethod",
    "NagphormerNet",
    "build_hop2token_input",
]
