"""Internal evaluation targets and phase measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .resources import ResourceMetrics


@dataclass(frozen=True)
class EvaluationTargets:
    labels: Any = None
    train_mask: Any = None
    val_mask: Any = None
    test_mask: Any = None


@dataclass
class RunMeasurements:
    fit_resource: ResourceMetrics | None = None
    prediction_resource: ResourceMetrics | None = None
    usercode_started: bool = False


def clone_optional_tensor(value: Any) -> Any:
    import torch

    if not isinstance(value, torch.Tensor):
        return None
    return value.detach().cpu().clone()


def count_model_parameters(model: Any) -> int:
    return int(sum(int(param.numel()) for param in model.parameters()))
