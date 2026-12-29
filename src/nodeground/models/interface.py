"""Common inputs and outputs for every NodeGround model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _visible_metric_payload(payload):
    visible = deepcopy(payload)
    for values in visible.get("metrics", {}).values():
        values.pop("test", None)
    visible.pop("test_score", None)
    return visible


class ModelData:
    """A lazily prepared graph with training and validation labels only.

    Test and otherwise unavailable labels are -1. Class metadata describes the
    dataset's full class universe, including classes absent from visible labels.
    """

    def __init__(self, loader: Callable[[], tuple[Any, int, str]]):
        self._loader = loader
        self._loaded: tuple[Any, int, str] | None = None

    def _load(self) -> tuple[Any, int, str]:
        if self._loaded is None:
            self._loaded = self._loader()
        return self._loaded

    @property
    def graph(self) -> Any:
        return self._load()[0]

    @property
    def num_classes(self) -> int:
        return self._load()[1]

    @property
    def task_type(self) -> str:
        return self._load()[2]


@dataclass(frozen=True)
class ModelContext:
    """Execution settings and train/validation evaluation without test targets."""

    args: Any
    results_dir: Path
    device: Any
    dataset_spec: Any
    data: ModelData
    _evaluator: Callable[..., dict[str, Any]] = field(repr=False)
    _default_candidate_recorder: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)
    _candidate_scope_factory: Callable[[int], Any] | None = field(default=None, repr=False)
    _candidate_trial_recorder: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)

    @property
    def dataset(self) -> str:
        return self.dataset_spec.name

    @property
    def label_ratio(self) -> str:
        ratio = getattr(self.args, "label_ratio", None)
        if ratio is not None:
            return str(ratio)
        return "-".join(str(round(100 * float(getattr(self.args, key)))) for key in (
            "train_ratio", "val_ratio", "test_ratio",
        ))

    @property
    def index(self) -> int:
        return int(self.args.index)

    @property
    def seed(self) -> int:
        return int(self.args.seed)

    @property
    def num_classes(self) -> int:
        return self.data.num_classes

    @property
    def task_type(self) -> str:
        return self.data.task_type

    def evaluate(self, predictions=None, *, logits, partition="validation", task_type=None) -> dict[str, Any]:
        """Score one visible partition; test evaluation belongs to result recording."""
        if partition not in {"validation", "train"}:
            raise ValueError("Model evaluation partition must be 'validation' or 'train'")
        return self._evaluator(
            predictions, logits=logits, task_type=task_type,
            metric_device=getattr(logits, "device", None),
            partition=partition,
        )

    def _evaluate_candidate(self, predictions=None, *, logits, task_type=None) -> dict[str, Any]:
        """Record native candidate observations using the original metric device."""
        return self._evaluator(
            predictions, logits=logits, task_type=task_type,
            metric_device=getattr(logits, "device", None),
        )

    def _candidate_scope(self, trial_id: int):
        return self._candidate_scope_factory(trial_id) if self._candidate_scope_factory else nullcontext()

    def _model_metric_view(self, payload):
        return _visible_metric_payload(payload) if self._candidate_scope_factory else payload

    def _record_default_candidate(self, summary: dict[str, Any]) -> None:
        """Retain the shared trainer's measured default independently of diagnostics."""
        if self._default_candidate_recorder is not None:
            self._default_candidate_recorder(summary)


@dataclass(frozen=True)
class FitReport:
    """Observed search candidates and the chosen configuration."""

    trials: list[dict[str, Any]] = field(default_factory=list)
    selected_trial_id: int | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_summary(cls, summary: dict[str, Any]) -> FitReport:
        tuned = summary.get("hp_tuned", {})
        return cls(
            trials=list(tuned.get("trials", []) or []),
            selected_trial_id=tuned.get("selected_trial_id"),
            summary=summary,
        )


@dataclass(frozen=True)
class Predictions:
    """Finite logits for every node, with optional class IDs and observations."""

    logits: Any
    predictions: Any = None
    num_parameters: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Model(ABC):
    """One fit/predict contract for registered and user-supplied models."""

    method_name: str
    display_name: str
    method_family: str = "supervised"
    supported_families: Sequence[str] = ("graph",)
    input_structure: str = "graph"

    def fit(self, data: ModelData, context: ModelContext) -> FitReport | None:
        """Prepare model state; training uses train_mask, selection uses val_mask."""
        return None

    @abstractmethod
    def predict(self, data: ModelData, context: ModelContext) -> Predictions:
        """Predict all nodes without accessing their held-out targets."""

    def supports_family(self, family: str) -> bool:
        return family in self.supported_families

    def finalize_summary(self, summary: dict, *, metric_payload: dict, context: ModelContext) -> dict:
        return summary
