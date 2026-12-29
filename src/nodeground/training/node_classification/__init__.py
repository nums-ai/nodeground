"""Public API for node-classification training utilities."""

from .settings import node_classification_settings


def __getattr__(name: str):
    """Keep settings usable without importing numerical or training dependencies."""

    if name == "NodeClassificationMethod":
        from .method import NodeClassificationMethod

        return NodeClassificationMethod
    if name in {
        "compute_supervised_loss", "evaluate_node_label_predictions",
        "infer_task_type", "predict_node_labels_from_logits",
    }:
        from nodeground.runtime import metrics

        return getattr(metrics, name)
    raise AttributeError(name)


__all__ = [
    "NodeClassificationMethod",
    "node_classification_settings",
    "compute_supervised_loss",
    "evaluate_node_label_predictions",
    "infer_task_type",
    "predict_node_labels_from_logits",
]
