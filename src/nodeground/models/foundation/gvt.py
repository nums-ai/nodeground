"""Graph View Space / RGVT foundation baseline.

This adapter follows the official View Space adaptation setting: a pretrained
RGVT encoder is frozen, target-dataset node representations are generated for
candidate recurrent depths, and only a lightweight predictor is trained.
"""

from __future__ import annotations

from .settings import (
    RGVT_CHECKPOINT_FILE,
    RGVT_UPSTREAM_COMMIT,
    RGVT_CHECKPOINT_URL,
    RGVT_CHECKPOINT_SHA256,
    RGVT_DEFAULTS,
    RGVT_SETTINGS,
    apply_gvt_defaults,
)

from nodeground.runtime.hparam_search import observed_trial_record

from nodeground.integrity import sha256
from nodeground.models.foundation.checkpoint_cache import download_checkpoint

from nodeground.runtime.types import count_model_parameters
from nodeground.runtime.seeding import requested_index

from nodeground.models.registry import get_method_spec

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from nodeground.models.interface import FitReport, Model, ModelContext, ModelData, Predictions
from nodeground.models.foundation.adaptation import (
    adapt_predictor,
)
from nodeground.models.foundation.adaptation import (
    build_trial_summary as _build_trial_summary,
)
from nodeground.models.foundation.adaptation import (
    has_labeled_train_context as _has_labeled_train_context,
)
from nodeground.models.foundation.adaptation import (
    validate_graph as _validate_adaptation_graph,
)
from nodeground.models.foundation.checkpoint_cache import (
    foundation_checkpoint_cache_dir,
    local_foundation_checkpoint_path,
    require_download_allowed,
)
from nodeground.runtime.hparam_search import (
    TrialRecords,
    clone_args_with_overrides,
)
from nodeground.runtime.resources import ResourceMetrics, add_resource_metrics, measure_execution
from nodeground.runtime.seeding import derive_split_seed, set_seed
from nodeground.training.node_classification.hparams import _get_hp_search_budget
from nodeground.runtime.metrics import (
    predict_node_labels_from_logits,
    selection_sort_key,
)
from nodeground.training.node_classification.seeding import (
    _derive_hp_search_seed,
    _derive_train_seed,
)


@dataclass(frozen=True)
class RGVTTrialResult:
    predictor_state_dict: dict[str, Tensor]
    num_parameters: int
    hparams: dict[str, Any]
    metric_payload: dict[str, Any]


class GraphViewMLP(nn.Module):
    def __init__(
        self, in_channels: int, hidden_channels: int, out_channels: int, n_layers: int
    ) -> None:
        super().__init__()
        if int(n_layers) < 1:
            raise ValueError("GraphViewMLP requires n_layers >= 1.")
        dims = [int(in_channels)]
        if int(n_layers) > 1:
            dims.extend([int(hidden_channels)] * (int(n_layers) - 1))
        dims.append(int(out_channels))
        self.lins = nn.ModuleList(
            nn.Linear(int(src), int(dst)) for src, dst in zip(dims[:-1], dims[1:])
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.lins:
            nn.init.orthogonal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.lins[:-1]:
            x = F.gelu(layer(x))
        return self.lins[-1](x)


class GraphViewTransformation(nn.Module):
    def __init__(self, *, adj_max_hop: int = 2, vt_depth: int = 2) -> None:
        super().__init__()
        if int(adj_max_hop) < 0:
            raise ValueError("rgvt_adj_max_hop must be >= 0.")
        self.adj_max_hop = int(adj_max_hop)
        channels = 1 + 2 * int(adj_max_hop)
        self.mlp = GraphViewMLP(channels, channels, 1, int(vt_depth))

    @staticmethod
    def build_adjacency_matrices(edge_index: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
        edge_index = edge_index.to(torch.long)
        row, col = edge_index
        dtype = torch.float32
        device = edge_index.device
        weights = torch.ones(row.numel(), dtype=dtype, device=device)
        deg = torch.zeros(int(num_nodes), dtype=dtype, device=device)
        deg.scatter_add_(0, row, weights)
        deg_inv = torch.where(deg != 0, 1.0 / deg, torch.zeros_like(deg))
        rw_weights = deg_inv[row] * weights
        a_rw = torch.sparse_coo_tensor(
            torch.stack([row, col]),
            rw_weights,
            (int(num_nodes), int(num_nodes)),
            device=device,
        ).coalesce()
        sym_index, sym_weight = gcn_norm(
            edge_index,
            None,
            int(num_nodes),
            False,
            True,
            "source_to_target",
            dtype,
        )
        a_sym = torch.sparse_coo_tensor(
            sym_index,
            sym_weight,
            (int(num_nodes), int(num_nodes)),
            device=device,
        ).coalesce()
        return a_rw, a_sym

    def view_stacking(self, x: Tensor, a_rw: Tensor, a_sym: Tensor) -> Tensor:
        num_nodes, feat_dim = x.shape
        num_views = 1 + 2 * self.adj_max_hop
        views = x.new_empty((int(num_nodes), int(feat_dim), int(num_views)))
        cursor = 0
        views[..., cursor] = x
        cursor += 1
        rw_value = x
        sym_value = x
        for _hop in range(1, self.adj_max_hop + 1):
            rw_value = torch.sparse.mm(a_rw, rw_value)
            views[..., cursor] = rw_value
            cursor += 1
            sym_value = torch.sparse.mm(a_sym, sym_value)
            views[..., cursor] = sym_value
            cursor += 1
        return views

    def forward(self, x: Tensor, *, a_rw: Tensor, a_sym: Tensor) -> Tensor:
        views = self.view_stacking(x, a_rw, a_sym)
        num_nodes, feat_dim, channels = views.shape
        out = self.mlp(views.reshape(-1, int(channels)))
        return out.view(int(num_nodes), int(feat_dim))


class RGVTPredictor(nn.Module):
    def __init__(self, *, in_dim: int, out_dim: int, predictor_type: str = "mlp") -> None:
        super().__init__()
        predictor_type = str(predictor_type).strip().lower()
        if predictor_type == "linear":
            self.net = nn.Linear(int(in_dim), int(out_dim))
        elif predictor_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(int(in_dim), 128),
                nn.ReLU(),
                nn.Linear(128, int(out_dim)),
            )
        else:
            raise ValueError(
                f"Unsupported rgvt_predictor_type={predictor_type!r}; expected 'mlp' or 'linear'."
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if module is self:
                continue
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def rgvt_cache_dir() -> Path:
    return foundation_checkpoint_cache_dir("gvt")


def _verify_checkpoint_sha(path: Path, expected_sha: str) -> None:
    actual = sha256(Path(path))
    if expected_sha and str(actual).lower() != str(expected_sha).lower():
        raise RuntimeError(
            f"RGVT checkpoint SHA256 mismatch for {path}: expected {expected_sha}, got {actual}."
        )


def resolve_rgvt_checkpoint(args: Any) -> Path:
    expected_sha = str(getattr(args, "rgvt_checkpoint_sha256", None) or RGVT_CHECKPOINT_SHA256)
    explicit_path = getattr(args, "rgvt_checkpoint_path", None)
    if explicit_path:
        path = Path(explicit_path)
        _verify_checkpoint_sha(path, expected_sha)
        return path
    local_path = local_foundation_checkpoint_path("gvt", RGVT_CHECKPOINT_FILE, args=args)
    if local_path is not None:
        _verify_checkpoint_sha(local_path, expected_sha)
        return local_path
    cache_dir = Path(getattr(args, "rgvt_checkpoint_cache_dir", rgvt_cache_dir()))
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache_dir / RGVT_CHECKPOINT_FILE
    if not checkpoint_path.exists():
        require_download_allowed(args, checkpoint_path)
        download_checkpoint(RGVT_CHECKPOINT_URL, checkpoint_path)
    _verify_checkpoint_sha(checkpoint_path, expected_sha)
    return checkpoint_path


def rgvt_hparams(args: Any) -> dict[str, Any]:
    return {"rgvt_depth": int(getattr(args, "rgvt_depth", 8))}


def _sample_rgvt_depth_trials(args: Any) -> list[dict[str, Any]]:
    budget = _get_hp_search_budget(args)
    if budget <= 1:
        return []
    default_depth = int(getattr(args, "rgvt_depth", getattr(args, "rgvt_max_depth", 8)))
    trials: list[dict[str, Any]] = []
    dimension = next(dim for dim in args.hp_search_space if dim.name == "rgvt_depth")
    if dimension.kind != "choice":
        raise ValueError("GVT depth search requires a choice dimension")
    for depth in dimension.values:
        if int(depth) == default_depth:
            continue
        trial_args = clone_args_with_overrides(args, {"rgvt_depth": int(depth)})
        trials.append({"params": {"rgvt_depth": int(depth)}, "hparams": rgvt_hparams(trial_args)})
        if len(trials) >= int(budget) - 1:
            break
    return trials


def build_rgvt_encoder(args: Any, checkpoint_path: Path, device: Any) -> GraphViewTransformation:
    encoder = GraphViewTransformation(
        adj_max_hop=int(getattr(args, "rgvt_adj_max_hop", 2)),
        vt_depth=int(getattr(args, "rgvt_vt_depth", 2)),
    ).to(device)
    state = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
    if (
        isinstance(state, Mapping)
        and "state_dict" in state
        and isinstance(state["state_dict"], Mapping)
    ):
        state = state["state_dict"]
    if not isinstance(state, Mapping):
        raise RuntimeError(
            f"RGVT checkpoint at {checkpoint_path} did not load as a state dictionary."
        )
    try:
        encoder.load_state_dict(dict(state), strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "RGVT checkpoint is incompatible with the requested encoder config "
            f"(adj_max_hop={getattr(args, 'rgvt_adj_max_hop', 2)}, vt_depth={getattr(args, 'rgvt_vt_depth', 2)})."
        ) from exc
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    return encoder


@torch.no_grad()
def recurrent_rgvt(
    encoder: GraphViewTransformation,
    x: Tensor,
    *,
    depth: int,
    a_rw: Tensor,
    a_sym: Tensor,
) -> Tensor:
    out = x
    for _ in range(int(depth)):
        out = encoder(out, a_rw=a_rw, a_sym=a_sym)
    return out


def _build_skipped_trial_record(
    *, trial_id: int, hparams: Mapping[str, Any], failure_reason: str, seed: int | None = None
) -> dict[str, Any]:
    return {
        "seed": seed,
        "trial_id": int(trial_id),
        "status": "skipped",
        "hparams": dict(hparams),
        "failure_reason": str(failure_reason).strip()[:1000],
    }


class GVTMethod(Model):
    settings = RGVT_SETTINGS
    display_name = get_method_spec("gvt").display_name
    method_family = get_method_spec("gvt").family
    supported_families = ("graph",)
    input_structure = "graph"

    def __init__(self, args) -> None:
        self.args = apply_gvt_defaults(args)
        self.method_name = "gvt"

    def _selection_key(self, metric_payload: Mapping[str, Any]) -> tuple[float, float]:
        return selection_sort_key(dict(metric_payload), split="val", tie_break_split="train")

    def _trial_seed(
        self,
        args: Any,
        *,
        dataset_name: str,
        split_index: int,
        fallback_seed: int,
        trial_index: int,
    ) -> int:
        experiment_index = getattr(args, "experiment_index", None)
        if experiment_index is not None:
            return int(
                experiment_index.hp_trial_seed(
                    dataset_name=str(dataset_name),
                    resolved_split_index=int(split_index),
                    trial_index=int(trial_index),
                )
            )
        return int(derive_split_seed(int(fallback_seed), int(trial_index)))

    def _make_predictor(
        self, *, args: Any, in_dim: int, out_dim: int, device: Any
    ) -> RGVTPredictor:
        return RGVTPredictor(
            in_dim=int(in_dim),
            out_dim=int(out_dim),
            predictor_type=str(getattr(args, "rgvt_predictor_type", "mlp")),
        ).to(device)

    def _run_depth_trial(
        self,
        *,
        trial_args: Any,
        graph: Data,
        encoder: GraphViewTransformation,
        a_rw: Tensor,
        a_sym: Tensor,
        task_type: str,
        num_classes: int,
        encoder_num_parameters: int,
        device: Any,
        evaluate,
    ) -> tuple[RGVTTrialResult, ResourceMetrics, ResourceMetrics]:
        depth = int(
            getattr(
                trial_args,
                "rgvt_depth",
                getattr(trial_args, "rgvt_max_depth", 8),
            )
        )
        representation, representation_resource = measure_execution(
            lambda: recurrent_rgvt(
                encoder,
                graph.x,
                depth=depth,
                a_rw=a_rw,
                a_sym=a_sym,
            ).detach(),
            device=device,
        )
        predictor = self._make_predictor(
            args=trial_args,
            in_dim=int(representation.size(1)),
            out_dim=int(num_classes),
            device=device,
        )
        adapted, train_resource, eval_resource = adapt_predictor(
            predictor=predictor,
            features=representation,
            graph=graph,
            task_type=task_type,
            args=trial_args,
            device=device,
            default_lr=0.005,
            method_name="RGVT",
            evaluate=evaluate,
        )
        inference_resource = add_resource_metrics(representation_resource, eval_resource)
        hparams = rgvt_hparams(trial_args)
        del predictor, representation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (
            RGVTTrialResult(
                predictor_state_dict=adapted.state_dict,
                num_parameters=int(encoder_num_parameters + adapted.num_parameters),
                hparams=hparams,
                metric_payload=adapted.metric_payload,
            ),
            train_resource,
            inference_resource,
        )

    def fit(self, data: ModelData, context: ModelContext) -> FitReport:
        if str(context.dataset_spec.family) != "graph":
            raise ValueError("Graph View Space currently supports graph datasets only.")
        split_index = requested_index(context.args)
        train_seed = _derive_train_seed(context.args, context.dataset_spec.name, split_index)
        hp_seed = _derive_hp_search_seed(context.args, context.dataset_spec.name, split_index)
        print(f"\n=== Evaluating Dataset: {context.dataset_spec.name} ===")
        print(f"[Graph View Space] Split index: {split_index}")
        print("[Graph View Space] Frozen RGVT encoder with predictor adaptation and depth search.")

        graph = data.graph
        graph.x = graph.x.to(torch.float32)
        graph.y = graph.y.view(-1).to(torch.long)
        graph = graph.to(context.device)
        labels = graph.y.view(-1).detach().cpu().long()
        num_nodes, num_classes = _validate_adaptation_graph(
            graph, labels, method_name="Graph View Space", num_classes=data.num_classes
        )
        if not _has_labeled_train_context(getattr(graph, "train_mask", None), labels):
            raise RuntimeError("Graph View Space requires at least one valid labeled train node.")
        task_type = context.task_type
        checkpoint_path = resolve_rgvt_checkpoint(self.args)
        encoder = build_rgvt_encoder(self.args, checkpoint_path, context.device)
        encoder_num_parameters = count_model_parameters(encoder)
        a_rw, a_sym = GraphViewTransformation.build_adjacency_matrices(
            graph.edge_index, int(num_nodes)
        )

        trial_records = TrialRecords(context.args)
        successful_trials = 0
        skipped_trials = 0
        total_train_resource = ResourceMetrics()
        total_inference_resource = ResourceMetrics()

        default_args = clone_args_with_overrides(
            self.args, {"rgvt_depth": int(self.args.rgvt_depth)}
        )
        set_seed(int(train_seed))
        default_result, default_train_resource, default_inference_resource = self._run_depth_trial(
            trial_args=default_args,
            graph=graph,
            encoder=encoder,
            a_rw=a_rw,
            a_sym=a_sym,
            task_type=task_type,
            num_classes=int(num_classes),
            encoder_num_parameters=int(encoder_num_parameters),
            device=context.device,
            evaluate=context._evaluate_candidate,
        )
        default_metric_payload = dict(default_result.metric_payload)
        default_summary = _build_trial_summary(
            metric_payload=default_metric_payload,
            train_resource=default_train_resource,
            inference_resource=default_inference_resource,
            num_parameters=default_result.num_parameters,
            hparams=default_result.hparams,
        )
        trial_records.append(
            observed_trial_record(
                trial_id=1,
                metric_payload=default_metric_payload,
                hparams=default_result.hparams,
                seed=int(train_seed),
            )
        )
        successful_trials += 1
        total_train_resource = add_resource_metrics(total_train_resource, default_train_resource)
        total_inference_resource = add_resource_metrics(
            total_inference_resource, default_inference_resource
        )

        best_result = default_result
        best_metric_payload = default_metric_payload
        best_summary = dict(default_summary)
        selected_args = default_args
        selected_trial_id = 1

        sampled_trials = _sample_rgvt_depth_trials(self.args)
        if sampled_trials:
            print(f"[Graph View Space] Running {len(sampled_trials)} additional depth trial(s).")
        for offset, sampled in enumerate(sampled_trials, start=2):
            trial_args = clone_args_with_overrides(self.args, sampled["params"])
            seed = self._trial_seed(
                self.args,
                dataset_name=str(context.dataset_spec.name),
                split_index=int(split_index),
                fallback_seed=int(hp_seed),
                trial_index=int(offset - 1),
            )
            set_seed(seed)
            try:
                trial_result, train_resource, inference_resource = self._run_depth_trial(
                    trial_args=trial_args,
                    graph=graph,
                    encoder=encoder,
                    a_rw=a_rw,
                    a_sym=a_sym,
                    task_type=task_type,
                    num_classes=int(num_classes),
                    encoder_num_parameters=int(encoder_num_parameters),
                    device=context.device,
                    evaluate=context._evaluate_candidate,
                )
                metric_payload = dict(trial_result.metric_payload)
                summary = _build_trial_summary(
                    metric_payload=metric_payload,
                    train_resource=train_resource,
                    inference_resource=inference_resource,
                    num_parameters=trial_result.num_parameters,
                    hparams=trial_result.hparams,
                )
                trial_records.append(
                    observed_trial_record(
                        trial_id=int(offset),
                        metric_payload=metric_payload,
                        hparams=trial_result.hparams,
                        seed=int(seed),
                    )
                )
                successful_trials += 1
                total_train_resource = add_resource_metrics(total_train_resource, train_resource)
                total_inference_resource = add_resource_metrics(
                    total_inference_resource, inference_resource
                )
                if self._selection_key(metric_payload) > self._selection_key(best_metric_payload):
                    best_result = trial_result
                    best_metric_payload = metric_payload
                    best_summary = dict(summary)
                    selected_args = trial_args
                    selected_trial_id = int(offset)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:  # noqa: BLE001
                skipped_trials += 1
                trial_records.append(
                    _build_skipped_trial_record(
                        trial_id=int(offset),
                        hparams=dict(sampled["hparams"]),
                        failure_reason=f"{type(exc).__name__}: {exc}",
                        seed=int(seed),
                    )
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        summary = {
            "default": dict(default_summary),
            "hp_tuned": {
                "selected": dict(best_summary),
                "search": {
                    "fit_stage_gpu_peak_allocated_bytes": max(
                        int(total_train_resource.gpu_peak_allocated_bytes),
                        int(total_inference_resource.gpu_peak_allocated_bytes),
                    ),
                    "completed_trials": len(trial_records),
                    "successful_trials": int(successful_trials),
                    "skipped_trials": int(skipped_trials),
                },
                "selected_trial_id": int(selected_trial_id),
                "trials": list(trial_records),
            },
        }
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._fit_state = {
            "graph": graph,
            "selected_args": selected_args,
            "selected_predictor_state_dict": dict(best_result.predictor_state_dict),
            "checkpoint_path": str(checkpoint_path),
            "num_classes": int(num_classes),
        }
        return FitReport.from_summary(
            summary,
        )

    def predict(self, data: ModelData, context: ModelContext) -> Predictions:
        del data
        graph = self._fit_state.get("graph")
        selected_args = self._fit_state.get("selected_args")
        state_dict = self._fit_state.get("selected_predictor_state_dict")
        checkpoint_path = self._fit_state.get("checkpoint_path")
        labels = getattr(graph, "y", None)
        if not isinstance(graph, Data):
            raise RuntimeError("Graph View Space fit did not retain a prediction graph.")
        if selected_args is None:
            raise RuntimeError("Graph View Space fit did not retain selected depth arguments.")
        if not isinstance(state_dict, Mapping):
            raise RuntimeError("Graph View Space fit did not retain selected predictor state.")
        if checkpoint_path is None:
            raise RuntimeError("Graph View Space fit did not retain checkpoint path.")
        if not isinstance(labels, Tensor):
            raise RuntimeError("Graph View Space fit did not retain labels.")
        num_classes = int(self._fit_state.get("num_classes", context.num_classes))
        encoder = build_rgvt_encoder(selected_args, Path(checkpoint_path), context.device)
        encoder_num_parameters = count_model_parameters(encoder)
        a_rw, a_sym = GraphViewTransformation.build_adjacency_matrices(
            graph.edge_index, int(graph.num_nodes)
        )
        with torch.no_grad():
            representation = recurrent_rgvt(
                encoder,
                graph.x,
                depth=int(selected_args.rgvt_depth),
                a_rw=a_rw,
                a_sym=a_sym,
            ).detach()
        predictor = self._make_predictor(
            args=selected_args,
            in_dim=int(representation.size(1)),
            out_dim=int(num_classes),
            device=context.device,
        )
        predictor.load_state_dict(dict(state_dict))
        predictor.eval()
        with torch.no_grad():
            logits = predictor(representation)
            predictions = predict_node_labels_from_logits(logits).detach().cpu().long()
            metric_logits = logits.detach().cpu().clone()
        predictor_num_parameters = count_model_parameters(predictor)
        del encoder, predictor, representation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Predictions(
            logits=metric_logits,
            predictions=predictions,
            num_parameters=int(encoder_num_parameters + predictor_num_parameters),
        )


__all__ = [
    "RGVT_CHECKPOINT_FILE",
    "RGVT_CHECKPOINT_SHA256",
    "RGVT_CHECKPOINT_URL",
    "RGVT_DEFAULTS",
    "RGVT_UPSTREAM_COMMIT",
    "GraphViewMLP",
    "GVTMethod",
    "GraphViewTransformation",
    "RGVTPredictor",
    "RGVTTrialResult",
    "apply_gvt_defaults",
    "build_rgvt_encoder",
    "recurrent_rgvt",
    "resolve_rgvt_checkpoint",
    "rgvt_hparams",
]
