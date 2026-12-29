"""Run frozen G2T-FM TabPFNv2 in its separately configured Python environment.

Pass temporary graph bundles to ``nodeground.integrations.g2tfm_external_icl``.
"""

from __future__ import annotations

from .settings import (
    G2TFM_SETTINGS,
    apply_g2tfm_icl_defaults,
)


from nodeground.runtime.hparam_search import observed_trial_record

from nodeground.integrations.g2tfm_client import (
    G2TFMExternalICLRunner,
    resolve_g2tfm_external_config,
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
    as_bool as _as_bool,
)
from nodeground.models.foundation.external import (
    validate_icl_graph,
)
from nodeground.models.foundation.external import (
    mask_to_numpy as _mask_to_numpy,
)
from nodeground.runtime.timing_schema import timing_fields
from nodeground.runtime.resources import ResourceMetrics, measure_execution
from nodeground.runtime.metrics import (
    _build_metric_payload,
)


@dataclass(frozen=True)
class G2TFMICLTrialResult:
    predictions: Tensor
    logits: Tensor
    num_parameters: int
    hparams: dict[str, Any]


def g2tfm_icl_effective_config(args: Any) -> dict[str, Any]:
    nfa_modes = getattr(args, "g2tfm_nfa_num_modes", ("mean",))
    if isinstance(nfa_modes, str):
        nfa_modes = tuple(part.strip() for part in nfa_modes.split(",") if part.strip())
    return {
        "g2tfm_num_policy": str(getattr(args, "g2tfm_num_policy", "standard")),
        "graph_encodings": {
            "preprocess": str(
                getattr(args, "g2tfm_graph_encoding_preprocess", "noisy-quantile-normal")
            ),
            "lap_pe": {"k": int(getattr(args, "g2tfm_lap_pe_k", 14))},
            "degree": {"log": _as_bool(getattr(args, "g2tfm_degree_log", True))},
            "pagerank": {"log": _as_bool(getattr(args, "g2tfm_pagerank_log", True))},
        },
        "nfa": {"num_modes": [str(mode) for mode in tuple(nfa_modes)]},
        "pearl": {
            "enabled": _as_bool(getattr(args, "g2tfm_pearl_enabled", True)),
            "batch_size": int(getattr(args, "g2tfm_pearl_batch_size", 8)),
            "output_dim": int(getattr(args, "g2tfm_pearl_output_dim", 16)),
            "backbone": {
                "type": str(getattr(args, "g2tfm_pearl_backbone_type", "BaseGraphBackbone")),
                "conv_name": str(getattr(args, "g2tfm_pearl_conv_name", "gcn")),
                "norm_name": str(getattr(args, "g2tfm_pearl_norm_name", "none")),
                "residual": _as_bool(getattr(args, "g2tfm_pearl_residual", False)),
                "n_layers": int(getattr(args, "g2tfm_pearl_n_layers", 3)),
                "d_hidden": int(getattr(args, "g2tfm_pearl_d_hidden", 512)),
                "dropout": float(getattr(args, "g2tfm_pearl_dropout", 0.1)),
                "activation": str(getattr(args, "g2tfm_pearl_activation", "gelu")),
            },
        },
    }


def g2tfm_icl_hparams(args: Any) -> dict[str, Any]:
    return {
        "g2tfm_backend": str(getattr(args, "g2tfm_backend", "tabpfnv2")),
        "g2tfm_n_epochs": int(getattr(args, "g2tfm_n_epochs", 0)),
    }


def _validate_g2tfm_inputs(
    graph: Data,
    labels: Tensor,
    *,
    num_classes: int,
) -> int:
    return validate_icl_graph(
        graph,
        labels,
        method_name="G2T-FM ICL",
        num_classes=num_classes,
    )


def build_g2tfm_icl_runner(
    *,
    source_root: Path,
    checkpoint_path: Path,
    args: Any,
    device: Any,
) -> G2TFMExternalICLRunner:
    return G2TFMExternalICLRunner(
        source_root=source_root,
        checkpoint_path=checkpoint_path,
        args=args,
        device=device,
        effective_config=g2tfm_icl_effective_config,
    )


def _g2tfm_resource_with_output_metadata(
    resource: ResourceMetrics, metadata: Mapping[str, Any]
) -> ResourceMetrics:
    peak = int(resource.gpu_peak_allocated_bytes)
    for key in ("inference_gpu_peak_allocated_bytes", "gpu_peak_allocated_bytes"):
        if key not in metadata:
            continue
        try:
            peak = max(peak, int(metadata.get(key) or 0))
        except (TypeError, ValueError):
            continue
        break
    return ResourceMetrics(
        wall_time_sec=float(resource.wall_time_sec), gpu_peak_allocated_bytes=int(peak)
    )


def _build_g2tfm_trial_summary(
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


class G2TFMMethod(Model):
    settings = G2TFM_SETTINGS
    display_name = get_method_spec("g2tfm").display_name
    method_family = get_method_spec("g2tfm").family
    supported_families = ("graph",)
    input_structure = "graph"

    def __init__(self, args) -> None:
        self.args = apply_g2tfm_icl_defaults(args)
        self.method_name = "g2tfm"

    def _run_trial(
        self,
        *,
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
    ) -> tuple[G2TFMICLTrialResult, ResourceMetrics, ResourceMetrics]:
        runner = build_g2tfm_icl_runner(
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
            args=self.args,
            device=device,
        )
        output, inference_resource = measure_execution(
            lambda: runner.predict(
                graph=graph,
                labels=labels,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                dataset_name=str(dataset_name),
                task_type=str(task_type),
                num_classes=int(num_classes),
            ),
            device=device,
        )
        inference_resource = _g2tfm_resource_with_output_metadata(
            inference_resource, output.metadata
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hparams = g2tfm_icl_hparams(self.args)
        return (
            G2TFMICLTrialResult(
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
            raise ValueError("G2T-FM ICL currently supports graph datasets only.")
        split_index = requested_index(context.args)
        print(f"\n=== Evaluating Dataset: {context.dataset_spec.name} ===")
        print(f"[G2T-FM ICL] Split index: {split_index}")
        print("[G2T-FM ICL] Frozen official TabPFNv2 path; n_epochs=0 and no HP search.")

        graph = data.graph
        graph.x = graph.x.to(torch.float32)
        graph = graph.cpu()
        labels = graph.y.view(-1).detach().cpu().long()
        task_type = context.task_type
        num_classes = _validate_g2tfm_inputs(graph, labels, num_classes=data.num_classes)
        train_mask_np = _mask_to_numpy(getattr(graph, "train_mask", None), labels)
        if not bool(train_mask_np.any()):
            raise RuntimeError("G2T-FM ICL requires at least one valid labeled train-context node.")
        train_classes = sorted(
            set(labels[torch.from_numpy(train_mask_np)].detach().cpu().long().tolist())
        )
        if len(train_classes) < 2:
            raise RuntimeError("G2T-FM ICL requires at least two classes in the train context.")

        external_config = resolve_g2tfm_external_config(self.args, run_device=context.device)
        source_root = external_config.source_dir
        checkpoint_path = external_config.checkpoint_path

        result, train_resource, inference_resource = self._run_trial(
            graph=graph,
            labels=labels,
            train_mask=getattr(graph, "train_mask", None),
            val_mask=getattr(graph, "val_mask", None),
            test_mask=getattr(graph, "test_mask", None),
            dataset_name=str(context.dataset_spec.name),
            task_type=task_type,
            num_classes=int(num_classes),
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
            device=context.device,
        )
        metric_payload = context._evaluate_candidate(
            result.predictions,
            logits=result.logits,
            task_type=task_type,
        )
        summary_block = _build_g2tfm_trial_summary(
            metric_payload=metric_payload,
            train_resource=train_resource,
            inference_resource=inference_resource,
            num_parameters=result.num_parameters,
            hparams=result.hparams,
        )
        trial_record = observed_trial_record(
            trial_id=1,
            metric_payload=metric_payload,
            hparams=result.hparams,
            seed=int(self.args.seed),
        )
        summary = {
            "default": dict(summary_block),
            "hp_tuned": {
                "selected": dict(summary_block),
                "search": {
                    "fit_stage_gpu_peak_allocated_bytes": max(
                        int(train_resource.gpu_peak_allocated_bytes),
                        int(inference_resource.gpu_peak_allocated_bytes),
                    ),
                    "completed_trials": 1,
                    "successful_trials": 1,
                    "skipped_trials": 0,
                },
                "selected_trial_id": 1,
                "trials": [trial_record],
            },
        }
        self._fit_state = {
            "graph": graph,
            "source_root": Path(source_root),
            "checkpoint_path": str(checkpoint_path),
            "task_type": task_type,
            "num_classes": int(num_classes),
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
        source_root = self._fit_state.get("source_root")
        checkpoint_path = self._fit_state.get("checkpoint_path")
        labels = getattr(graph, "y", None)
        if not isinstance(graph, Data):
            raise RuntimeError("G2T-FM ICL fit did not retain a prediction graph.")
        if source_root is None or checkpoint_path is None:
            raise RuntimeError("G2T-FM ICL fit did not retain source/checkpoint paths.")
        if labels is None:
            raise RuntimeError("G2T-FM ICL fit did not retain evaluation labels.")

        task_type = str(self._fit_state.get("task_type") or context.task_type)
        num_classes = int(self._fit_state.get("num_classes", context.num_classes))
        runner = build_g2tfm_icl_runner(
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
            args=self.args,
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
            num_classes=int(num_classes),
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
    "G2TFMMethod",
    "G2TFMICLTrialResult",
    "apply_g2tfm_icl_defaults",
    "build_g2tfm_icl_runner",
    "g2tfm_icl_effective_config",
    "g2tfm_icl_hparams",
]
