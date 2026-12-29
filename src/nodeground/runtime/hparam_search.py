"""Shared hyperparameter search helpers."""

from __future__ import annotations

import math
import random
import json
from pathlib import Path
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any


EXECUTION_SETTING_KEYS = frozenset({
    "method", "dataset", "index", "seed", "experiment_index", "device", "results_dir",
    "train_seed", "hp_search_seed",
    "train_ratio", "val_ratio", "test_ratio", "hp_search_space", "hp_search_budget",
    "require_fixed_split", "model_entrypoint", "label_ratio", "dataset_load_kwargs", "local_files_only",
})


@dataclass(frozen=True)
class SearchDimension:
    """One searchable hyperparameter dimension."""

    name: str
    kind: str
    values: Sequence[Any] = ()
    low: float | None = None
    high: float | None = None

    def sample(self, rng: random.Random) -> Any:
        kind = str(self.kind).strip().lower()
        if kind == "choice":
            values = self.values
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise TypeError(
                    f"SearchDimension {self.name!r} with kind='choice' requires "
                    f"an iterable 'values' sequence; got {type(values).__name__}."
                )
            if not values:
                raise ValueError(f"SearchDimension {self.name!r} requires non-empty values.")
            return rng.choice(list(values))
        if kind == "uniform":
            if self.low is None or self.high is None:
                raise ValueError(f"SearchDimension {self.name!r} requires low/high.")
            return float(rng.uniform(float(self.low), float(self.high)))
        if kind == "loguniform":
            if self.low is None or self.high is None:
                raise ValueError(f"SearchDimension {self.name!r} requires low/high.")
            low = float(self.low)
            high = float(self.high)
            if low <= 0.0 or high <= 0.0:
                raise ValueError(f"SearchDimension {self.name!r} loguniform bounds must be > 0.")
            return float(math.exp(rng.uniform(math.log(low), math.log(high))))
        if kind == "randint":
            if self.low is None or self.high is None:
                raise ValueError(f"SearchDimension {self.name!r} requires low/high.")
            return int(rng.randint(int(self.low), int(self.high)))
        raise ValueError(f"Unsupported search dimension kind {self.kind!r}.")


def sample_search_space(
    search_space: Sequence[SearchDimension],
    *,
    rng: random.Random,
) -> dict[str, Any]:
    """Sample one hyperparameter configuration from the given search space."""

    sampled: dict[str, Any] = {}
    for dim in search_space:
        sampled[str(dim.name)] = dim.sample(rng)
    return sampled


def clone_args_with_overrides(args: Any, overrides: Mapping[str, Any]) -> Any:
    """Create a shallow args clone with overridden attributes."""

    protected = set(overrides) & EXECUTION_SETTING_KEYS
    if protected:
        raise ValueError(f"Search cannot override execution settings: {sorted(protected)}")
    if hasattr(args, "__dict__"):
        data = dict(vars(args))
    elif isinstance(args, Mapping):
        data = dict(args)
    else:
        raise TypeError(
            "clone_args_with_overrides expects an args object with __dict__ or Mapping interface."
        )
    data.update(dict(overrides))
    return SimpleNamespace(**data)




__all__ = [
    "SearchDimension",
    "clone_args_with_overrides",
    "sample_search_space",
    "observed_trial_record",
]


class TrialRecords(list):
    """Persist completed candidate observations even if the cell is interrupted."""

    def __init__(self, args, *, persist=None):
        super().__init__()
        self._persist = persist
        root = getattr(args, "results_dir", None)
        self.path = Path(root) / "trial-observations.json" if root else None

    def append(self, record):
        super().append(record)
        if self._persist is not None:
            self._persist(record)
            return
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".pending")
            temporary.write_text(json.dumps(self, indent=2, allow_nan=False) + "\n")
            temporary.replace(self.path)


def observed_trial_record(trial_id, metric_payload, hparams, *, seed=None):
    """Record a successful observed candidate without changing its metric values."""
    from .metrics import _build_metric_payload

    record = {"seed": seed, "trial_id": int(trial_id), "status": "ok", "hparams": dict(hparams)}
    record.update(_build_metric_payload(dict(metric_payload)))
    return record
