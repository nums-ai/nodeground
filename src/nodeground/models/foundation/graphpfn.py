"""GraphPFN 1.3 in-context foundation baseline.

The official GraphPFN package and frozen 1.3 adapter checkpoint run in an
isolated environment. Target train labels are used only as ICL context.
"""

from __future__ import annotations

from .settings import (
    GRAPHPFN_ICL_DEFAULTS,
    GRAPHPFN_ICL_PCA_SEARCH_VALUES,
    GRAPHPFN_ICL_HP_SEARCH_SPACE,
    GRAPHPFN_SETTINGS,
    apply_graphpfn_icl_defaults,
)

from nodeground.runtime.hparam_search import observed_trial_record

from nodeground.integrations.graphpfn_client import (
    GraphPFNExternalICLRunner,
    resolve_graphpfn_external_config,
)

from nodeground.runtime.seeding import requested_index

from nodeground.models.registry import get_method_spec

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from nodeground.models.interface import FitReport, Model, ModelContext, ModelData, Predictions
from nodeground.models.foundation.external import (
    validate_icl_graph,
)
from nodeground.models.foundation.external import (
    mask_to_numpy as _mask_to_numpy,
)
from nodeground.runtime.timing_schema import timing_fields
from nodeground.runtime.hparam_search import (
    TrialRecords,
    clone_args_with_overrides,
)
from nodeground.runtime.resources import (
    ResourceMetrics,
    add_resource_metrics,
    measure_execution,
)
from nodeground.training.node_classification.hparams import _get_hp_search_budget
from nodeground.runtime.metrics import (
    _build_metric_payload,
    selection_sort_key,
)


@dataclass(frozen=True)
class GraphPFNICLTrialResult:
    predictions: Tensor
    logits: Tensor
    num_parameters: int
    hparams: dict[str, Any]


def graphpfn_icl_preprocessing_hparams(args: Any) -> dict[str, Any]:
    pca_dim = int(getattr(args, "graphpfn_pca_dim", 64))
    return {
        "graphpfn_pca_dim": pca_dim,
        "graphpfn_pca_enabled": pca_dim > 0,
    }


def _sample_graphpfn_icl_preprocessing_trials(args: Any) -> list[dict[str, Any]]:
    search_budget = _get_hp_search_budget(args)
    if search_budget <= 1:
        return []
    seen = {int(getattr(args, "graphpfn_pca_dim", 64))}
    sampled_trials: list[dict[str, Any]] = []
    dimension = next(dim for dim in args.hp_search_space if dim.name == "graphpfn_pca_dim")
    if dimension.kind != "choice":
        raise ValueError("GraphPFN PCA search requires a choice dimension")
    for pca_dim in dimension.values:
        pca_dim = int(pca_dim)
        if pca_dim in seen:
            continue
        seen.add(pca_dim)
        trial_args = clone_args_with_overrides(args, {"graphpfn_pca_dim": pca_dim})
        sampled_trials.append(
            {
                "params": {"graphpfn_pca_dim": pca_dim},
                "hparams": graphpfn_icl_preprocessing_hparams(trial_args),
            }
        )
        if len(sampled_trials) >= int(search_budget) - 1:
            break
    return sampled_trials


def _validate_graphpfn_inputs(
    graph: Data,
    labels: Tensor,
    args: Any,
    *,
    num_classes: int,
) -> int:
    max_nodes = getattr(
        args,
        "graphpfn_max_nodes",
        GRAPHPFN_ICL_DEFAULTS["graphpfn_max_nodes"],
    )
    return validate_icl_graph(
        graph,
        labels,
        method_name="GraphPFN ICL",
        num_classes=num_classes,
        max_nodes=int(max_nodes) if max_nodes is not None else None,
    )


def build_graphpfn_icl_runner(
    *,
    source_root: Path,
    checkpoint_path: Path,
    args: Any,
    device: Any,
) -> GraphPFNExternalICLRunner:
    return GraphPFNExternalICLRunner(
        source_root=source_root,
        checkpoint_path=checkpoint_path,
        args=args,
        device=device,
    )


def _graphpfn_resource_with_output_metadata(
    resource: ResourceMetrics,
    metadata: Mapping[str, Any],
) -> ResourceMetrics:
    peak = int(resource.gpu_peak_allocated_bytes)
    for key in ("inference_gpu_peak_allocated_bytes", "gpu_peak_allocated_bytes"):
        if key in metadata:
            try:
                peak = max(peak, int(metadata.get(key) or 0))
            except (TypeError, ValueError):
                pass
            break
    return ResourceMetrics(
        wall_time_sec=float(resource.wall_time_sec), gpu_peak_allocated_bytes=peak
    )


def _build_graphpfn_trial_summary(
    *,
    metric_payload: Mapping[str, Any],
    train_resource: ResourceMetrics,
    inference_resource: ResourceMetrics,
    num_parameters: int,
    hparams: Mapping[str, Any],
) -> dict[str, Any]:
    summary = {
        **timing_fields(
            fit_seconds=train_resource.wall_time_sec,
            prediction_seconds=inference_resource.wall_time_sec,
        ),
        "peak_gpu_memory_train": int(train_resource.gpu_peak_allocated_bytes),
        "peak_gpu_memory_inference": int(inference_resource.gpu_peak_allocated_bytes),
        "num_parameters": int(num_parameters),
        "hparams": dict(hparams),
    }
    summary.update(_build_metric_payload(dict(metric_payload)))
    return summary


def _build_graphpfn_skipped_trial_record(
    *, trial_id: int, hparams: Mapping[str, Any], failure_reason: str, seed: int | None = None
) -> dict[str, Any]:
    return {
        "seed": seed,
        "trial_id": int(trial_id),
        "status": "skipped",
        "hparams": dict(hparams),
        "failure_reason": str(failure_reason).strip()[:1000],
    }


class GraphPFNMethod(Model):
    settings = GRAPHPFN_SETTINGS
    display_name = get_method_spec("graphpfn").display_name
    method_family = get_method_spec("graphpfn").family
    supported_families = ("graph",)
    input_structure = "graph"

    def __init__(self, args) -> None:
        self.args = apply_graphpfn_icl_defaults(args)
        self.method_name = "graphpfn"

    def _selection_key(self, metric_payload: Mapping[str, Any]) -> tuple[float, float]:
        return selection_sort_key(dict(metric_payload), split="val", tie_break_split="train")

    def _run_trial(
        self,
        *,
        trial_args: Any,
        graph: Data,
        labels: Tensor,
        train_mask: Tensor | None,
        val_mask: Tensor | None,
        test_mask: Tensor | None,
        dataset_name: str,
        task_type: str,
        num_classes: int,
        source_root: Path,
        checkpoint_path: Path,
        device: Any,
    ) -> tuple[GraphPFNICLTrialResult, ResourceMetrics, ResourceMetrics]:
        runner = build_graphpfn_icl_runner(
            source_root=source_root,
            checkpoint_path=checkpoint_path,
            args=trial_args,
            device=device,
        )
        output, inference_resource = measure_execution(
            lambda: runner.predict(
                graph=graph,
                labels=labels,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                dataset_name=dataset_name,
                task_type=task_type,
                num_classes=num_classes,
            ),
            device=device,
        )
        inference_resource = _graphpfn_resource_with_output_metadata(
            inference_resource, output.metadata
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hparams = graphpfn_icl_preprocessing_hparams(trial_args)
        return (
            GraphPFNICLTrialResult(
                predictions=output.predictions.detach().cpu().long(),
                logits=output.logits.detach().cpu().clone(),
                num_parameters=int(output.num_parameters),
                hparams=dict(hparams),
            ),
            ResourceMetrics(),
            inference_resource,
        )

    def fit(self, data: ModelData, context: ModelContext) -> FitReport:
        if str(context.dataset_spec.family) != "graph":
            raise ValueError("GraphPFN ICL currently supports graph datasets only.")
        split_index = requested_index(context.args)
        print(f"\n=== Evaluating Dataset: {context.dataset_spec.name} ===")
        print(f"[GraphPFN 1.3 ICL] Split index: {split_index}")
        print("[GraphPFN 1.3 ICL] Frozen official checkpoint with PCA preprocessing search.")

        graph = data.graph
        graph.x = graph.x.to(torch.float32)
        graph = graph.cpu()
        labels = graph.y.view(-1).detach().cpu().long()
        task_type = context.task_type
        num_classes = _validate_graphpfn_inputs(
            graph, labels, self.args, num_classes=data.num_classes
        )
        if not bool(_mask_to_numpy(getattr(graph, "train_mask", None), labels).any()):
            raise RuntimeError(
                "GraphPFN ICL requires at least one valid labeled train-context node."
            )

        external_config = resolve_graphpfn_external_config(self.args, run_device=context.device)
        source_root = external_config.source_dir
        checkpoint_path = external_config.checkpoint_path

        trial_records = TrialRecords(context.args)
        skipped_trials = 0
        successful_trials = 0
        total_train_resource = ResourceMetrics()
        total_inference_resource = ResourceMetrics()
        default_args = clone_args_with_overrides(
            self.args,
            {"graphpfn_pca_dim": int(self.args.graphpfn_pca_dim)},
        )
        selected_args = default_args
        selected_trial_id = 1

        default_result, default_train_resource, default_inference_resource = self._run_trial(
            trial_args=default_args,
            graph=graph,
            labels=labels,
            train_mask=getattr(graph, "train_mask", None),
            val_mask=getattr(graph, "val_mask", None),
            test_mask=getattr(graph, "test_mask", None),
            dataset_name=str(context.dataset_spec.name),
            task_type=task_type,
            num_classes=num_classes,
            source_root=source_root,
            checkpoint_path=checkpoint_path,
            device=context.device,
        )
        default_metric_payload = context._evaluate_candidate(
            default_result.predictions,
            logits=default_result.logits,
            task_type=task_type,
        )
        default_summary = _build_graphpfn_trial_summary(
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
                seed=int(self.args.seed),
            )
        )
        successful_trials += 1
        total_train_resource = add_resource_metrics(total_train_resource, default_train_resource)
        total_inference_resource = add_resource_metrics(
            total_inference_resource, default_inference_resource
        )
        best_metric_payload = dict(default_metric_payload)
        best_summary = dict(default_summary)

        sampled_trials = _sample_graphpfn_icl_preprocessing_trials(self.args)
        if sampled_trials:
            print(
                f"[GraphPFN 1.3 ICL] Running {len(sampled_trials)} additional preprocessing trial(s)."
            )
        for offset, sampled in enumerate(sampled_trials, start=2):
            trial_args = clone_args_with_overrides(self.args, sampled["params"])
            try:
                trial_result, train_resource, inference_resource = self._run_trial(
                    trial_args=trial_args,
                    graph=graph,
                    labels=labels,
                    train_mask=getattr(graph, "train_mask", None),
                    val_mask=getattr(graph, "val_mask", None),
                    test_mask=getattr(graph, "test_mask", None),
                    dataset_name=str(context.dataset_spec.name),
                    task_type=task_type,
                    num_classes=num_classes,
                    source_root=source_root,
                    checkpoint_path=checkpoint_path,
                    device=context.device,
                )
                metric_payload = context._evaluate_candidate(
                    trial_result.predictions,
                    logits=trial_result.logits,
                    task_type=task_type,
                )
                summary = _build_graphpfn_trial_summary(
                    metric_payload=metric_payload,
                    train_resource=train_resource,
                    inference_resource=inference_resource,
                    num_parameters=trial_result.num_parameters,
                    hparams=trial_result.hparams,
                )
                trial_records.append(
                    observed_trial_record(
                        trial_id=offset,
                        metric_payload=metric_payload,
                        hparams=trial_result.hparams,
                        seed=int(self.args.seed),
                    )
                )
                successful_trials += 1
                total_train_resource = add_resource_metrics(total_train_resource, train_resource)
                total_inference_resource = add_resource_metrics(
                    total_inference_resource, inference_resource
                )
                if self._selection_key(metric_payload) > self._selection_key(best_metric_payload):
                    best_metric_payload = dict(metric_payload)
                    best_summary = dict(summary)
                    selected_args = trial_args
                    selected_trial_id = offset
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:  # noqa: BLE001
                skipped_trials += 1
                trial_records.append(
                    _build_graphpfn_skipped_trial_record(
                        trial_id=offset,
                        hparams=dict(sampled["hparams"]),
                        failure_reason=f"{type(exc).__name__}: {exc}",
                        seed=int(self.args.seed),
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
                    "successful_trials": successful_trials,
                    "skipped_trials": skipped_trials,
                },
                "selected_trial_id": selected_trial_id,
                "trials": list(trial_records),
            },
        }
        self._fit_state = {
            "graph": graph,
            "selected_args": selected_args,
            "source_root": source_root,
            "checkpoint_path": str(checkpoint_path),
            "task_type": task_type,
            "num_classes": num_classes,
        }
        return FitReport.from_summary(
            summary,
        )

    def predict(
        self,
        data: ModelData,
        context: ModelContext,
    ) -> Predictions:
        graph = self._fit_state.get("graph")
        selected_args = self._fit_state.get("selected_args")
        source_root = self._fit_state.get("source_root")
        checkpoint_path = self._fit_state.get("checkpoint_path")
        labels = getattr(graph, "y", None)
        if not isinstance(graph, Data):
            raise RuntimeError("GraphPFN ICL fit did not retain a prediction graph.")
        if selected_args is None:
            raise RuntimeError("GraphPFN ICL fit did not retain selected preprocessing arguments.")
        if source_root is None or checkpoint_path is None:
            raise RuntimeError("GraphPFN ICL fit did not retain source/checkpoint paths.")
        if labels is None:
            raise RuntimeError("GraphPFN ICL fit did not retain evaluation labels.")

        task_type = str(self._fit_state.get("task_type") or context.task_type)
        num_classes = int(self._fit_state.get("num_classes", context.num_classes))
        runner = build_graphpfn_icl_runner(
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
            args=selected_args,
            device=context.device,
        )
        output = runner.predict(
            graph=graph,
            labels=labels,
            train_mask=getattr(graph, "train_mask", None),
            val_mask=getattr(graph, "val_mask", None),
            test_mask=getattr(graph, "test_mask", None),
            dataset_name=str(context.dataset_spec.name),
            task_type=task_type,
            num_classes=num_classes,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Predictions(
            logits=output.logits.detach().cpu().clone(),
            predictions=output.predictions.detach().cpu().long(),
            num_parameters=int(output.num_parameters),
            metadata={
                "inference_gpu_peak_allocated_bytes": int(
                    output.metadata.get("inference_gpu_peak_allocated_bytes", 0) or 0
                )
            },
        )


__all__ = [
    "GRAPHPFN_ICL_DEFAULTS",
    "GRAPHPFN_ICL_HP_SEARCH_SPACE",
    "GRAPHPFN_ICL_PCA_SEARCH_VALUES",
    "GraphPFNMethod",
    "GraphPFNICLTrialResult",
    "apply_graphpfn_icl_defaults",
    "build_graphpfn_icl_runner",
    "graphpfn_icl_preprocessing_hparams",
]
