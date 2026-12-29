"""Hyperparameter defaulting and sampling helpers."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any

import numpy as np

from nodeground.runtime.hparam_search import sample_search_space
from nodeground.runtime.seeding import derive_split_seed

from .constants import DEFAULT_HP_SEARCH_BUDGET


def _get_hp_search_budget(args) -> int:
    value = getattr(args, "hp_search_budget", DEFAULT_HP_SEARCH_BUDGET)
    return max(1, int(DEFAULT_HP_SEARCH_BUDGET if value is None else value))


def _get_hp_search_space(args) -> Sequence[Any]:
    return tuple(getattr(args, "hp_search_space", ()) or ())


def _normalize_hparam_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _normalize_hparam_value(inner) for key, inner in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalize_hparam_value(inner) for inner in value]
    return value


def _canonicalize_hparams(hparams: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): _normalize_hparam_value(value) for key, value in sorted(dict(hparams).items())
    }


def _hparam_signature(hparams: dict[str, Any]) -> str:
    return json.dumps(_canonicalize_hparams(hparams), sort_keys=True, separators=(",", ":"))


def _sample_unique_hparams(
    *,
    args,
    dataset_name: str,
    split_index: int,
    split_seed: int,
    search_space: Sequence[Any],
    max_trials: int,
    seen_signatures: set[str],
) -> list[dict[str, Any]]:
    sampled_trials: list[dict[str, Any]] = []
    attempts = 0
    trial_index = 0
    max_attempts = max_trials * 100
    experiment_index = getattr(args, "experiment_index", None)
    while len(sampled_trials) < max_trials:
        if attempts >= max_attempts:
            break
        if experiment_index is not None:
            trial_seed = int(
                experiment_index.hp_trial_seed(
                    dataset_name=str(dataset_name),
                    resolved_split_index=int(split_index),
                    trial_index=trial_index,
                )
            )
        else:
            trial_seed = int(derive_split_seed(split_seed, trial_index))
        trial_index += 1
        attempts += 1
        sampled = sample_search_space(search_space, rng=random.Random(trial_seed))
        signature = _hparam_signature(sampled)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        sampled_trials.append(
            {
                "seed": int(trial_seed),
                "params": _canonicalize_hparams(sampled),
            }
        )
    return sampled_trials


__all__ = [
    "_canonicalize_hparams",
    "_get_hp_search_budget",
    "_get_hp_search_space",
    "_hparam_signature",
    "_sample_unique_hparams",
]
