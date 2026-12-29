"""Compose model settings with shared training defaults and search dimensions."""

from collections.abc import Mapping, Sequence
from typing import Any

from nodeground.models.settings import MethodSettings
from nodeground.runtime.hparam_search import SearchDimension

from .constants import SHARED_TRAINING_HP_DEFAULTS, SHARED_TRAINING_HP_SEARCH_SPACE


def node_classification_settings(
    method_defaults: Mapping[str, Any],
    method_hp_search_space: Sequence[SearchDimension],
) -> MethodSettings:
    """Model declarations override shared keys while retaining their search order."""
    dimensions = tuple(method_hp_search_space)
    names = [dimension.name for dimension in dimensions]
    if len(set(names)) != len(names):
        raise ValueError("Search dimensions must have distinct names")
    return MethodSettings(
        defaults={**SHARED_TRAINING_HP_DEFAULTS, **method_defaults},
        search_space=dimensions
        + tuple(
            dimension
            for dimension in SHARED_TRAINING_HP_SEARCH_SPACE
            if dimension.name not in names
        ),
    )
