"""Method-side base class for node-classification benchmarks."""

from __future__ import annotations

import inspect

from nodeground.runtime.types import count_model_parameters
from nodeground.runtime.seeding import requested_index

import torch
from torch_geometric.data import Data

from nodeground.models import Model, ModelData, ModelContext, FitReport, Predictions
from nodeground.runtime.seeding import set_seed


from .constants import SHARED_TRAINING_HP_DEFAULTS
from .fit import (
    _build_trial_summary as _build_trial_summary_impl,
)
from .fit import (
    _default_hparams as _default_hparams_impl,
)
from .fit import (
    _fit_once as _fit_once_impl,
)
from .fit import (
    _fit_with_search as _fit_with_search_impl,
)
from nodeground.runtime.metrics import (
    _format_metric_summary,
    _metric_block,
    _metric_display_name,
    _selection_value,
    compute_supervised_loss,
    predict_node_labels_from_logits,
    selection_metric_name_for_task,
    selection_sort_key,
)
from .seeding import _derive_hp_search_seed, _derive_split_seed, _derive_train_seed
from nodeground.data.spec import DatasetSpec


class NodeClassificationMethod(Model):
    """Method-side base class for node-classification benchmarks."""

    input_structure = "graph"

    def __init__(self, **config):
        self.config = dict(config)

    def build_predictor_input(
        self,
        graph: Data,
        dataset_spec: DatasetSpec,
        context: ModelContext,
    ) -> torch.Tensor:
        del dataset_spec, context
        features = getattr(graph, "x", None)
        if not isinstance(features, torch.Tensor):
            raise RuntimeError("Loaded graph does not contain node features.")
        return features

    def build_predictor(self, *, args, in_dim: int, out_dim: int) -> torch.nn.Module:
        del args, in_dim, out_dim
        raise NotImplementedError(
            f"{self.__class__.__name__} must override build_predictor with method-owned model construction."
        )

    def validate_predictor_input(self, predictor_input: torch.Tensor) -> None:
        if not isinstance(predictor_input, torch.Tensor) or predictor_input.dim() != 2:
            raise RuntimeError(f"{self.method_name} must provide a 2D predictor input tensor.")

    def predictor_input_feature_dim(self, predictor_input: torch.Tensor) -> int:
        self.validate_predictor_input(predictor_input)
        return int(predictor_input.size(1))

    def build_optimizer(self, predictor: torch.nn.Module, args):
        predictor_lr = getattr(args, "predictor_lr", SHARED_TRAINING_HP_DEFAULTS["predictor_lr"])
        if predictor_lr is None:
            predictor_lr = SHARED_TRAINING_HP_DEFAULTS["predictor_lr"]
        predictor_weight_decay = getattr(
            args,
            "predictor_weight_decay",
            SHARED_TRAINING_HP_DEFAULTS["predictor_weight_decay"],
        )
        if predictor_weight_decay is None:
            predictor_weight_decay = SHARED_TRAINING_HP_DEFAULTS["predictor_weight_decay"]
        return torch.optim.Adam(
            predictor.parameters(),
            lr=float(predictor_lr),
            weight_decay=float(predictor_weight_decay),
        )

    def compute_loss(
        self,
        *,
        logits: torch.Tensor,
        aux_loss: torch.Tensor | None,
        graph: Data,
        predictor_input: torch.Tensor,
        predictor: torch.nn.Module,
        args,
        task_type: str,
    ) -> torch.Tensor:
        del predictor_input, predictor, args
        train_mask = getattr(graph, "train_mask", None)
        labels = graph.y
        loss = compute_supervised_loss(
            logits,
            labels,
            task_type=task_type,
            mask=train_mask,
        )
        if aux_loss is not None:
            loss = loss + aux_loss
        return loss

    def selection_metric_name(self, task_type: str) -> str:
        return f"val_{selection_metric_name_for_task(task_type)}"

    def selection_key(self, metric_payload: dict[str, object]) -> tuple[float, float]:
        return selection_sort_key(metric_payload, split="val", tie_break_split="train")

    def _forward_predictor(
        self,
        predictor: torch.nn.Module,
        graph: Data,
        predictor_input: torch.Tensor,
    ):
        signature = inspect.signature(getattr(predictor, "forward", predictor))
        try:
            signature.bind(graph, predictor_input)
        except TypeError:
            signature.bind(predictor_input)
            return predictor(predictor_input)
        return predictor(graph, predictor_input)

    def _prepare_predictor(
        self,
        predictor: torch.nn.Module,
        graph: Data,
        predictor_input: torch.Tensor,
    ) -> torch.nn.Module:
        del predictor_input
        prepare_fn = getattr(predictor, "prepare_model", None)
        if callable(prepare_fn):
            prepare_fn(graph)
        return predictor

    def _extract_logits_and_aux_loss(self, output):
        if isinstance(output, torch.Tensor):
            return output, None
        if isinstance(output, (tuple, list)) and output:
            logits = output[0]
            if not isinstance(logits, torch.Tensor):
                raise TypeError("Model output tuple must start with logits.")
            aux = output[1] if len(output) > 1 else None
            if isinstance(aux, torch.Tensor):
                return logits, aux
            if isinstance(aux, (tuple, list)) and aux and isinstance(aux[0], torch.Tensor):
                return logits, aux[0]
            return logits, None
        raise TypeError(f"Unsupported model output type: {type(output)!r}")

    def _default_hparams(self, args):
        return _default_hparams_impl(args)

    def _build_trial_summary(self, *, result, metric_payload):
        summary = _build_trial_summary_impl(result=result, metric_payload=metric_payload)
        return self._context._model_metric_view(summary)

    def _fit_once(
        self,
        *,
        graph: Data,
        predictor_input: torch.Tensor,
        args,
        task_type: str,
        show_progress: bool,
    ):
        return _fit_once_impl(
            self,
            graph=graph,
            predictor_input=predictor_input,
            args=args,
            task_type=task_type,
            show_progress=show_progress,
        )

    def _fit_with_search(
        self,
        *,
        graph: Data,
        predictor_input: torch.Tensor,
        task_type: str,
        args,
        hp_search_seed: int,
    ):
        return _fit_with_search_impl(
            self,
            graph=graph,
            predictor_input=predictor_input,
            task_type=task_type,
            args=args,
            hp_search_seed=hp_search_seed,
        )

    def fit(
        self,
        data: ModelData,
        context: ModelContext,
    ) -> FitReport:
        self._context = context
        self.args = context.args
        self.method_name = str(context.args.method)
        dataset_spec = context.dataset_spec
        split_index = requested_index(context.args)
        split_seed = _derive_split_seed(context.args, dataset_spec.name)
        train_seed = _derive_train_seed(context.args, dataset_spec.name, split_index)
        hp_search_seed = _derive_hp_search_seed(context.args, dataset_spec.name, split_index)

        print(f"\n=== Evaluating Dataset: {dataset_spec.name} ===")
        print(f"[Node Cls] Split index: {split_index}")
        print(f"[Node Cls] Dataset group={dataset_spec.group}")
        print(
            f"[Node Cls] Seeds | split={split_seed} | train={train_seed} | hp_search={hp_search_seed}"
        )

        set_seed(train_seed)
        graph = data.graph
        if hasattr(graph, "x") and graph.x is not None:
            graph.x = graph.x.to(torch.float32)
        graph = graph.to(context.device)
        predictor_input = self.build_predictor_input(graph, dataset_spec, context)
        self.validate_predictor_input(predictor_input)
        predictor_input = predictor_input.detach()
        predictor_input.requires_grad_(False)
        if predictor_input.device != context.device:
            predictor_input = predictor_input.to(context.device)

        print(
            "[Node Cls] Predictor input: "
            f"{tuple(int(v) for v in predictor_input.shape)} on {predictor_input.device}"
        )
        task_type = context.task_type
        print(
            f"[Node Cls] Task type: {task_type} | selection metric: {selection_metric_name_for_task(task_type)} (minimize)"
        )
        fit_result = self._fit_with_search(
            graph=graph,
            predictor_input=predictor_input,
            task_type=task_type,
            args=context.args,
            hp_search_seed=hp_search_seed,
        )
        context._record_default_candidate(fit_result["default_summary"])
        summary = {
            "default": dict(fit_result["default_summary"] or {}),
            "hp_tuned": {
                "selected": dict(fit_result["selected_summary"]),
                "search": dict(fit_result["search_summary"] or {}),
                "selected_trial_id": int(fit_result["selected_trial_id"] or 1),
                "trials": list(fit_result.get("trial_records", []) or []),
            },
        }
        default_summary = dict(summary["default"])
        selected = dict(summary["hp_tuned"]["selected"])
        acc_metric_name = "acc"
        format_metrics = _format_metric_summary
        if context._candidate_scope_factory is not None:
            def format_metrics(metrics):
                return (
                    f"train={100.0 * float(metrics.get('train', 0.0)):.2f}% | "
                    f"val={100.0 * float(metrics.get('val', 0.0)):.2f}%"
                )
        print(
            f"[Node Cls] Default predictor accuracy: "
            f"{format_metrics(_metric_block(default_summary, acc_metric_name))}"
        )
        print(
            f"[Node Cls] Tuned predictor accuracy: "
            f"{format_metrics(_metric_block(selected, acc_metric_name))}"
        )
        print(
            f"[Node Cls] Tuned predictor {_metric_display_name(task_type)}: "
            f"train={_selection_value(selected, split='train'):.4f} | "
            f"val={_selection_value(selected, split='val'):.4f}"
            + (f" | test={_selection_value(selected, split='test'):.4f}"
               if context._candidate_scope_factory is None else "")
        )
        self._fit_state = {
            "graph": graph,
            "predictor_input": fit_result.get("selected_predictor_input", predictor_input),
            "selected_predictor_args": fit_result["selected_predictor_args"],
            "selected_predictor_state_dict": fit_result["selected_predictor_state_dict"],
        }
        return FitReport.from_summary(summary)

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
            raise RuntimeError("Method fit did not retain a prediction graph.")
        if not isinstance(predictor_input, torch.Tensor):
            raise RuntimeError("Method fit did not retain predictor inputs.")
        if selected_args is None or not selected_state_dict:
            raise RuntimeError("Method fit did not retain the selected predictor state.")
        if not isinstance(labels, torch.Tensor):
            raise RuntimeError("Method fit did not retain labels for predictor reconstruction.")
        predictor = self.build_predictor(
            args=selected_args,
            in_dim=self.predictor_input_feature_dim(predictor_input),
            out_dim=data.num_classes,
        ).to(context.device)
        predictor = self._prepare_predictor(
            predictor,
            graph,
            predictor_input,
        )
        predictor.load_state_dict(selected_state_dict)
        predictor.eval()
        with torch.no_grad():
            logits, _ = self._extract_logits_and_aux_loss(
                self._forward_predictor(predictor, graph, predictor_input)
            )
            predictions = predict_node_labels_from_logits(logits).detach().cpu().clone()
            metric_logits = logits.detach().cpu().clone()
        num_parameters = count_model_parameters(predictor)
        del predictor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Predictions(
            logits=metric_logits,
            predictions=predictions,
            num_parameters=int(num_parameters),
        )

    def _measure(self, fn, *, device):
        from nodeground.runtime.resources import measure_execution

        return measure_execution(fn, device=device)


__all__ = ["NodeClassificationMethod"]
