"""Prepare common model inputs and retain fixed evaluation targets separately."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy

from nodeground.models import ModelData
from nodeground.models.interface import _visible_metric_payload

from .hparam_search import TrialRecords
from .types import EvaluationTargets, clone_optional_tensor


class CandidateObservations:
    """Keep complete shared-trainer observations outside the custom model."""

    def __init__(self, args, evaluator, validate_metrics):
        self._evaluator = evaluator
        self._validate_metrics = validate_metrics
        self._trial_id = None
        self._metrics = {}
        self.trials = TrialRecords(args)

    @contextmanager
    def scope(self, trial_id):
        previous = self._trial_id
        if trial_id == 1:
            self._metrics.clear()
            self.trials.clear()
        self._metrics.pop(trial_id, None)
        self._trial_id = trial_id
        try:
            yield
        finally:
            self._trial_id = previous

    def evaluate(self, predictions=None, **kwargs):
        payload = self._evaluator(predictions, **kwargs)
        if kwargs.get("partition") is not None:
            return payload
        self._validate_metrics(payload)
        if self._trial_id is not None:
            self._metrics[self._trial_id] = deepcopy(payload)
        return _visible_metric_payload(payload)

    def record_trial(self, record):
        observed = deepcopy(record)
        metrics = self._metrics.get(record["trial_id"])
        if record.get("status") == "ok" and metrics is not None:
            observed.update(deepcopy(metrics))
        self.trials.append(observed)

    def default_summary(self, summary):
        if 1 not in self._metrics:
            return None
        observed = deepcopy(summary)
        observed.update(deepcopy(self._metrics[1]))
        return observed


class ModelInput:
    def __init__(self, loader):
        self._targets: EvaluationTargets | None = None
        self.data = ModelData(lambda: self._load(loader))

    def _load(self, loader):
        import torch

        from .metrics import infer_task_type

        graph = loader()
        labels = clone_optional_tensor(graph.y)
        valid = labels[labels >= 0]
        if not valid.numel():
            raise ValueError("Dataset has no labeled classes")
        num_classes = int(valid.max().item()) + 1
        task_type = infer_task_type(labels)
        self._targets = EvaluationTargets(
            labels=labels,
            train_mask=clone_optional_tensor(graph.train_mask),
            val_mask=clone_optional_tensor(graph.val_mask),
            test_mask=clone_optional_tensor(graph.test_mask),
        )
        visible = graph.train_mask | graph.val_mask
        graph.y = torch.where(visible, graph.y, torch.full_like(graph.y, -1))
        return graph, num_classes, task_type

    def evaluate(self, predictions=None, *, logits, task_type=None, metric_device=None,
                 partition=None):
        import torch

        from .metrics import evaluate_node_label_predictions, predict_node_labels_from_logits

        if partition not in {None, "validation", "train"}:
            raise ValueError("Model evaluation partition must be 'validation' or 'train'")
        logits = torch.as_tensor(logits)
        self.data.graph
        targets = self._targets
        if predictions is None:
            predictions = predict_node_labels_from_logits(logits)
        else:
            predictions = torch.as_tensor(predictions)
        labels = targets.labels
        masks = [targets.train_mask, targets.val_mask, targets.test_mask]
        if partition is not None:
            selected = 1 if partition == "validation" else 0
            masks = [mask if index == selected else None for index, mask in enumerate(masks)]
        if metric_device is not None:
            labels = labels.to(metric_device)
            masks = [mask.to(metric_device) if mask is not None else None for mask in masks]
        payload = evaluate_node_label_predictions(
            predictions, labels,
            train_mask=masks[0],
            val_mask=masks[1],
            test_mask=masks[2],
            task_type=task_type or self.data.task_type,
            logits=logits,
        )
        if partition is None:
            return payload
        split = "val" if partition == "validation" else "train"
        return {
            "task_type": payload["task_type"],
            "selection": payload["selection"],
            "metrics": {
                name: {split: values[split]} for name, values in payload["metrics"].items()
            },
        }


def prepare_model_input(args, dataset_spec) -> ModelInput:
    from nodeground.data.load import build_load_dataset_kwargs_from_args, load_dataset
    from nodeground.runtime.seeding import requested_index

    def load():
        kwargs = build_load_dataset_kwargs_from_args(
            args, data_name=dataset_spec.name, split_index=requested_index(args),
        )
        return load_dataset(dataset_spec.name, **kwargs)

    return ModelInput(load)
