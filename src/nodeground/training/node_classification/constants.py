"""Shared constants for node-classification training."""

from __future__ import annotations

from nodeground.runtime.hparam_search import SearchDimension

DEFAULT_HP_SEARCH_BUDGET = 200
SHARED_TRAINING_HP_DEFAULTS = {
    "predictor_lr": 0.01,
    "predictor_weight_decay": 5e-4,
    "predictor_max_epochs": 2500,
    "predictor_patience": 100,
}
SHARED_TRAINING_HP_SEARCH_SPACE = (
    SearchDimension("predictor_lr", kind="choice", values=(1e-3, 5e-3, 1e-2)),
    SearchDimension("predictor_weight_decay", kind="choice", values=(0.0, 5e-4, 5e-5)),
    SearchDimension("predictor_max_epochs", kind="choice", values=(2500,)),
    SearchDimension("predictor_patience", kind="choice", values=(20, 100)),
)


__all__ = [
    "DEFAULT_HP_SEARCH_BUDGET",
    "SHARED_TRAINING_HP_DEFAULTS",
    "SHARED_TRAINING_HP_SEARCH_SPACE",
]
