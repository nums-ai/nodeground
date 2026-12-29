"""Self-contained Polynormer method.

This follows the official no-BatchNorm Polynormer implementation: a local
equivariant attention warmup followed by global linear attention fine-tuning.
"""

from __future__ import annotations

from .settings import (
    POLYNORMER_DEFAULTS,
    POLYNORMER_HP_SEARCH_SPACE,
    POLYNORMER_SETTINGS,
)

from nodeground.runtime.types import count_model_parameters

from nodeground.models.registry import get_method_spec

from typing import Any

import torch
import torch.nn.functional as F
from fastprogress import progress_bar
from torch import Tensor, nn
from torch_geometric.nn import GATConv
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

from nodeground.runtime.resources import ResourceMetrics, add_resource_metrics
from nodeground.training.node_classification import NodeClassificationMethod
from nodeground.training.node_classification.constants import (
    SHARED_TRAINING_HP_DEFAULTS,
)
from nodeground.training.node_classification.fit import _assert_finite_metric_payload, _assert_finite_scalar, _assert_finite_tensor, _build_metric_payload
from nodeground.runtime.metrics import (
    evaluate_node_label_predictions,
    predict_node_labels_from_logits,
    selection_metric_name_for_task,
    selection_sort_key,
)


def apply_polynormer_defaults(args: Any) -> Any:
    return POLYNORMER_SETTINGS.apply(args)


def _clone_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


class PolynormerGlobalAttention(nn.Module):
    """Official-style sigmoid-kernel global attention."""

    def __init__(
        self,
        *,
        head_dim: int,
        heads: int,
        num_layers: int,
        beta: float,
        dropout: float,
        qk_shared: bool = True,
    ) -> None:
        super().__init__()
        if int(num_layers) < 1:
            raise ValueError("polynormer_global_layers must be >= 1.")
        self.head_dim = int(head_dim)
        self.heads = int(heads)
        self.num_layers = int(num_layers)
        self.beta = float(beta)
        self.dropout = float(dropout)
        self.qk_shared = bool(qk_shared)
        self.inner_dim = self.head_dim * self.heads

        if self.beta < 0:
            self.betas = nn.Parameter(torch.zeros(self.num_layers, self.inner_dim))
        else:
            self.betas = nn.Parameter(torch.ones(self.num_layers, self.inner_dim) * self.beta)

        self.h_lins = nn.ModuleList(
            nn.Linear(self.inner_dim, self.inner_dim) for _ in range(self.num_layers)
        )
        self.q_lins = nn.ModuleList()
        if not self.qk_shared:
            self.q_lins = nn.ModuleList(
                nn.Linear(self.inner_dim, self.inner_dim) for _ in range(self.num_layers)
            )
        self.k_lins = nn.ModuleList(
            nn.Linear(self.inner_dim, self.inner_dim) for _ in range(self.num_layers)
        )
        self.v_lins = nn.ModuleList(
            nn.Linear(self.inner_dim, self.inner_dim) for _ in range(self.num_layers)
        )
        self.lns = nn.ModuleList(nn.LayerNorm(self.inner_dim) for _ in range(self.num_layers))
        self.lin_out = nn.Linear(self.inner_dim, self.inner_dim)

    def reset_parameters(self) -> None:
        for h_lin in self.h_lins:
            h_lin.reset_parameters()
        for q_lin in self.q_lins:
            q_lin.reset_parameters()
        for k_lin in self.k_lins:
            k_lin.reset_parameters()
        for v_lin in self.v_lins:
            v_lin.reset_parameters()
        for norm in self.lns:
            norm.reset_parameters()
        if self.beta < 0:
            nn.init.xavier_normal_(self.betas)
        else:
            nn.init.constant_(self.betas, self.beta)
        self.lin_out.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        num_nodes = int(x.size(0))
        for idx in range(self.num_layers):
            h = self.h_lins[idx](x)
            key = torch.sigmoid(self.k_lins[idx](x)).view(num_nodes, self.head_dim, self.heads)
            if self.qk_shared:
                query = key
            else:
                query = torch.sigmoid(self.q_lins[idx](x)).view(
                    num_nodes, self.head_dim, self.heads
                )
            value = self.v_lins[idx](x).view(num_nodes, self.head_dim, self.heads)

            key_value = torch.einsum("ndh,nmh->dmh", key, value)
            numerator = torch.einsum("ndh,dmh->nmh", query, key_value)
            key_sum = torch.einsum("ndh->dh", key)
            denominator = torch.einsum("ndh,dh->nh", query, key_sum).unsqueeze(1)

            if self.beta < 0:
                beta = torch.sigmoid(self.betas[idx]).unsqueeze(0)
            else:
                beta = self.betas[idx].unsqueeze(0)
            x = (numerator / denominator.clamp_min(1e-12)).reshape(num_nodes, -1)
            x = self.lns[idx](x) * (h + beta)
            x = F.relu(self.lin_out(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class PolynormerNet(nn.Module):
    """No-BatchNorm Polynormer network returning raw logits."""

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        local_layers: int,
        global_layers: int,
        in_dropout: float,
        dropout: float,
        global_dropout: float,
        heads: int,
        beta: float,
        pre_ln: bool,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        heads = int(heads)
        if heads < 1:
            raise ValueError("polynormer_num_heads must be >= 1.")
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by polynormer_num_heads.")
        if int(local_layers) < 1:
            raise ValueError("polynormer_local_layers must be >= 1.")
        self.in_drop = float(in_dropout)
        self.dropout = float(dropout)
        self.pre_ln = bool(pre_ln)
        self.beta = float(beta)
        self.local_layers = int(local_layers)
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.inner_dim = self.head_dim * self.heads
        self.register_buffer("_global_flag", torch.tensor(False), persistent=True)
        self.register_buffer(
            "_prepared_edge_index", torch.empty(2, 0, dtype=torch.long), persistent=False
        )

        if self.beta < 0:
            self.betas = nn.Parameter(torch.zeros(self.local_layers, self.inner_dim))
        else:
            self.betas = nn.Parameter(torch.ones(self.local_layers, self.inner_dim) * self.beta)

        self.h_lins = nn.ModuleList()
        self.local_convs = nn.ModuleList()
        self.lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        self.pre_lns = nn.ModuleList() if self.pre_ln else None

        for _ in range(self.local_layers):
            self.h_lins.append(nn.Linear(self.inner_dim, self.inner_dim))
            self.local_convs.append(
                GATConv(
                    self.inner_dim,
                    self.head_dim,
                    heads=self.heads,
                    concat=True,
                    add_self_loops=False,
                    bias=False,
                )
            )
            self.lins.append(nn.Linear(self.inner_dim, self.inner_dim))
            self.lns.append(nn.LayerNorm(self.inner_dim))
            if self.pre_lns is not None:
                self.pre_lns.append(nn.LayerNorm(self.inner_dim))

        self.lin_in = nn.Linear(int(in_dim), self.inner_dim)
        self.ln = nn.LayerNorm(self.inner_dim)
        self.global_attn = PolynormerGlobalAttention(
            head_dim=self.head_dim,
            heads=self.heads,
            num_layers=int(global_layers),
            beta=self.beta,
            dropout=float(global_dropout),
            qk_shared=True,
        )
        self.pred_local = nn.Linear(self.inner_dim, int(out_dim))
        self.pred_global = nn.Linear(self.inner_dim, int(out_dim))
        self.reset_parameters()

    @property
    def _global(self) -> bool:
        return bool(self._global_flag.item())

    @_global.setter
    def _global(self, value: bool) -> None:
        self._global_flag.fill_(bool(value))

    def reset_parameters(self) -> None:
        for local_conv in self.local_convs:
            local_conv.reset_parameters()
        for lin in self.lins:
            lin.reset_parameters()
        for h_lin in self.h_lins:
            h_lin.reset_parameters()
        for norm in self.lns:
            norm.reset_parameters()
        if self.pre_lns is not None:
            for norm in self.pre_lns:
                norm.reset_parameters()
        self.lin_in.reset_parameters()
        self.ln.reset_parameters()
        self.global_attn.reset_parameters()
        self.pred_local.reset_parameters()
        self.pred_global.reset_parameters()
        if self.beta < 0:
            nn.init.xavier_normal_(self.betas)
        else:
            nn.init.constant_(self.betas, self.beta)

    def prepare_model(self, graph) -> None:
        edge_index = getattr(graph, "edge_index", None)
        if not isinstance(edge_index, Tensor):
            raise RuntimeError("Polynormer requires graph.edge_index.")
        num_nodes = int(getattr(graph, "num_nodes", 0) or 0)
        if num_nodes <= 0:
            x = getattr(graph, "x", None)
            if isinstance(x, Tensor):
                num_nodes = int(x.size(0))
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        self._prepared_edge_index = edge_index.to(
            device=self._prepared_edge_index.device,
            dtype=torch.long,
        )

    def forward(self, graph, features: Tensor) -> Tensor:
        edge_index = self._prepared_edge_index
        if edge_index.numel() == 0:
            edge_index = getattr(graph, "edge_index", None)
            if not isinstance(edge_index, Tensor):
                raise RuntimeError("Polynormer requires graph.edge_index.")

        x = F.dropout(features, p=self.in_drop, training=self.training)
        x = self.lin_in(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x_local: Tensor | int = 0
        for idx, local_conv in enumerate(self.local_convs):
            if self.pre_lns is not None:
                x = self.pre_lns[idx](x)
            h = F.relu(self.h_lins[idx](x))
            x = local_conv(x, edge_index) + self.lins[idx](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.beta < 0:
                beta = torch.sigmoid(self.betas[idx]).unsqueeze(0)
            else:
                beta = self.betas[idx].unsqueeze(0)
            x = (1.0 - beta) * self.lns[idx](h * x) + beta * x
            x_local = x_local + x

        if self._global:
            x_global = self.global_attn(self.ln(x_local))
            return self.pred_global(x_global)
        return self.pred_local(x_local)


class PolynormerMethod(NodeClassificationMethod):
    settings = POLYNORMER_SETTINGS
    method_name = "polynormer"
    display_name = get_method_spec("polynormer").display_name
    method_family = get_method_spec("polynormer").family
    supported_families = ("graph",)

    def __init__(self, args) -> None:
        super().__init__()
        self.args = apply_polynormer_defaults(args)

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> nn.Module:
        return PolynormerNet(
            in_dim=int(in_dim),
            hidden_dim=int(getattr(args, "hidden_dim", POLYNORMER_DEFAULTS["hidden_dim"])),
            out_dim=int(out_dim),
            local_layers=int(
                getattr(
                    args, "polynormer_local_layers", POLYNORMER_DEFAULTS["polynormer_local_layers"]
                )
            ),
            global_layers=int(
                getattr(
                    args,
                    "polynormer_global_layers",
                    POLYNORMER_DEFAULTS["polynormer_global_layers"],
                )
            ),
            in_dropout=float(
                getattr(args, "polynormer_in_dropout", POLYNORMER_DEFAULTS["polynormer_in_dropout"])
            ),
            dropout=float(
                getattr(args, "polynormer_dropout", POLYNORMER_DEFAULTS["polynormer_dropout"])
            ),
            global_dropout=float(
                getattr(
                    args,
                    "polynormer_global_dropout",
                    POLYNORMER_DEFAULTS["polynormer_global_dropout"],
                )
            ),
            heads=int(
                getattr(args, "polynormer_num_heads", POLYNORMER_DEFAULTS["polynormer_num_heads"])
            ),
            beta=float(getattr(args, "polynormer_beta", POLYNORMER_DEFAULTS["polynormer_beta"])),
            pre_ln=bool(
                getattr(args, "polynormer_pre_ln", POLYNORMER_DEFAULTS["polynormer_pre_ln"])
            ),
        ).to(args.device)

    def _fit_once(
        self,
        *,
        graph,
        predictor_input: Tensor,
        args,
        task_type: str,
        show_progress: bool,
    ) -> dict[str, Any]:
        labels = graph.y
        predictor = self.build_predictor(
            args=args,
            in_dim=int(predictor_input.size(1)),
            out_dim=self._context.num_classes,
        )
        predictor = self._prepare_predictor(predictor, graph, predictor_input)
        optimizer = self.build_optimizer(predictor, args)
        patience = getattr(
            args, "predictor_patience", SHARED_TRAINING_HP_DEFAULTS["predictor_patience"]
        )
        if patience is None:
            patience = SHARED_TRAINING_HP_DEFAULTS["predictor_patience"]
        patience = int(patience)
        max_epochs = getattr(
            args, "predictor_max_epochs", SHARED_TRAINING_HP_DEFAULTS["predictor_max_epochs"]
        )
        if max_epochs is None:
            max_epochs = SHARED_TRAINING_HP_DEFAULTS["predictor_max_epochs"]
        max_epochs = max(1, int(max_epochs))
        requested_local_epochs = getattr(
            args, "polynormer_local_epochs", POLYNORMER_DEFAULTS["polynormer_local_epochs"]
        )
        local_epochs = max(1, min(max_epochs, int(requested_local_epochs)))

        val_mask = getattr(graph, "val_mask", None)

        train_resource = ResourceMetrics()
        validation_resource = ResourceMetrics()
        device = predictor_input.device
        best_state_dict: dict[str, Tensor] | None = None
        best_key = (float("-inf"), float("-inf"))
        no_improve = 0

        epoch_iter = range(1, max_epochs + 1)
        if show_progress:
            epoch_iter = progress_bar(epoch_iter, leave=True)
            epoch_iter.comment = self.method_name

        for epoch in epoch_iter:
            if epoch == local_epochs + 1:
                if best_state_dict is not None:
                    predictor.load_state_dict(best_state_dict)
                predictor._global = True
                best_state_dict = None
                best_key = (float("-inf"), float("-inf"))
                no_improve = 0

            def _train_step():
                predictor.train()
                optimizer.zero_grad(set_to_none=True)
                logits, aux_loss = self._extract_logits_and_aux_loss(
                    self._forward_predictor(predictor, graph, predictor_input)
                )
                loss = self.compute_loss(
                    logits=logits,
                    aux_loss=aux_loss,
                    graph=graph,
                    predictor_input=predictor_input,
                    predictor=predictor,
                    args=args,
                    task_type=task_type,
                )
                _assert_finite_tensor(loss, name="train loss")
                loss.backward()
                optimizer.step()
                return loss

            loss, train_metrics = self._measure(_train_step, device=device)
            train_resource = add_resource_metrics(train_resource, train_metrics)
            _assert_finite_scalar(float(loss.item()), name="train loss")

            def _val_eval_step():
                predictor.eval()
                with torch.no_grad():
                    logits, _ = self._extract_logits_and_aux_loss(
                        self._forward_predictor(predictor, graph, predictor_input)
                    )
                    _assert_finite_tensor(logits, name="validation logits")
                    predictions = predict_node_labels_from_logits(logits)
                    metric_payload = evaluate_node_label_predictions(
                        predictions,
                        labels,
                        train_mask=None,
                        val_mask=val_mask,
                        test_mask=None,
                        task_type=task_type,
                        logits=logits,
                    )
                val_block = dict(
                    dict(metric_payload.get("metrics", {}) or {}).get(
                        selection_metric_name_for_task(task_type),
                        {},
                    )
                    or {}
                )
                return float(val_block.get("val", 0.0))

            val_score, eval_metrics = self._measure(_val_eval_step, device=device)
            validation_resource = add_resource_metrics(validation_resource, eval_metrics)
            _assert_finite_scalar(float(val_score), name=self.selection_metric_name(task_type))

            current_key = selection_sort_key(
                {
                    "task_type": task_type,
                    "selection": {
                        "metric": selection_metric_name_for_task(task_type),
                        "mode": "min",
                    },
                    "metrics": {
                        selection_metric_name_for_task(task_type): {
                            "train": float(loss.item()),
                            "val": float(val_score),
                            "test": 0.0,
                        }
                    },
                },
                split="val",
                tie_break_split="train",
            )
            if current_key > best_key:
                best_key = current_key
                best_state_dict = _clone_state_dict(predictor)
                no_improve = 0
            else:
                no_improve += 1

            if show_progress:
                phase = "global" if bool(getattr(predictor, "_global", False)) else "local"
                epoch_iter.comment = (
                    f"{self.method_name}:{phase} | loss={float(loss.item()):.4f} | "
                    f"best_{self.selection_metric_name(task_type)}={-best_key[0]:.4f}"
                )
            if patience and no_improve >= patience:
                if not bool(getattr(predictor, "_global", False)) and epoch < local_epochs:
                    continue
                break

        if best_state_dict is None:
            raise RuntimeError(
                f"{self.method_name} training did not produce a valid best checkpoint."
            )
        predictor.load_state_dict(best_state_dict)

        def _final_eval_step():
            predictor.eval()
            with torch.no_grad():
                logits, _ = self._extract_logits_and_aux_loss(
                    self._forward_predictor(predictor, graph, predictor_input)
                )
                _assert_finite_tensor(logits, name="final logits")
                predictions = predict_node_labels_from_logits(logits)
                metric_payload = self._context._evaluate_candidate(predictions, logits=logits, task_type=task_type)
            return predictions, logits.detach().cpu().clone(), metric_payload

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
            "predictions": best_predictions.detach().cpu().clone(),
            "metric_logits": best_metric_logits.detach().cpu().clone(),
            "metrics": _build_metric_payload(best_metric_payload),
            "best_state_dict": best_state_dict,
            "num_parameters": int(num_parameters),
            "train_resource": train_resource.to_dict(),
            "validation_resource": validation_resource.to_dict(),
            "inference_resource": final_eval_metrics.to_dict(),
        }


__all__ = [
    "POLYNORMER_DEFAULTS",
    "POLYNORMER_HP_SEARCH_SPACE",
    "PolynormerMethod",
    "PolynormerNet",
    "apply_polynormer_defaults",
]
