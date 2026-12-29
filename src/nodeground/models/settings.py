"""Default values, ordered search dimensions, and accepted adapter options."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from nodeground.runtime.hparam_search import SearchDimension


@dataclass(frozen=True)
class MethodSettings:
    defaults: Mapping[str, Any]
    search_space: Sequence[SearchDimension] | Callable[[Any], Sequence[SearchDimension]] = ()
    option_keys: frozenset[str] = frozenset()

    def apply_defaults(self, args: Any) -> Any:
        for key, value in self.defaults.items():
            if not hasattr(args, key) or getattr(args, key) is None:
                setattr(args, key, value)
        return args

    def resolve_search_space(self, args: Any) -> tuple[SearchDimension, ...]:
        space = self.search_space(args) if callable(self.search_space) else self.search_space
        dimensions = tuple(space)
        names = [dimension.name for dimension in dimensions]
        if len(set(names)) != len(names):
            raise ValueError("Search dimensions must have distinct names")
        return dimensions

    def apply(self, args: Any) -> Any:
        self.apply_defaults(args)
        args.hp_search_space = self.resolve_search_space(args)
        return args

    def validate_options(
        self,
        options: Mapping[str, Any],
        *,
        method_name: str,
        additional_keys: frozenset[str] = frozenset(),
    ) -> None:
        unknown = set(options) - self.defaults.keys() - self.option_keys - additional_keys
        if unknown:
            raise ValueError(f"Unknown settings for {method_name}: {sorted(unknown)}")


def _settings_module(method_name: str):
    from importlib import import_module

    from .registry import get_method_spec

    spec = get_method_spec(method_name)
    return import_module(f"nodeground.models.{spec.family}.settings")


def settings_for_method(method_name: str) -> MethodSettings:
    """Read native declarations without importing model implementations."""
    return _settings_module(method_name).METHOD_SETTINGS[method_name]


def apply_method_settings(method_name: str, args: Any) -> Any:
    """Resolve the same defaults and normalization used by a native adapter."""
    module = _settings_module(method_name)
    if hasattr(module, "DEFAULT_APPLIERS"):
        return module.DEFAULT_APPLIERS[method_name](args)
    return module.METHOD_SETTINGS[method_name].apply(args)


def inspect_method_settings(method_name: str) -> dict[str, Any]:
    """Return resolved defaults, ordered search dimensions, and optional keys."""
    from types import SimpleNamespace

    from nodeground.data.spec import DATA_OPTION_KEYS

    args = apply_method_settings(method_name, SimpleNamespace(method=method_name))
    defaults = {
        key: value for key, value in vars(args).items()
        if key not in {"method", "hp_search_space"}
    }
    return {
        "defaults": defaults,
        "search_space": [vars(dimension) for dimension in args.hp_search_space],
        "option_keys": sorted(
            (settings_for_method(method_name).option_keys | DATA_OPTION_KEYS) - defaults.keys()
        ),
    }


def method_recipe(
    method_name: str, *, options=None, search_overrides=None, model_settings=None,
    native=True, include_checkpoint=True, context=None,
) -> dict[str, Any]:
    """Describe fixed model options and ordered search dimensions without runtime paths."""
    from types import SimpleNamespace

    from nodeground.data.spec import DATA_OPTION_KEYS
    from nodeground.runtime.hparam_search import EXECUTION_SETTING_KEYS
    from nodeground.runtime.preflight import validate_search_overrides

    options = dict(options or {})
    args = SimpleNamespace(**{**(context or {}), **options, "method": method_name})
    declaration = settings_for_method(method_name) if native else model_settings
    if native:
        apply_method_settings(method_name, args)
    elif declaration is not None:
        declaration.apply(args)
    dimensions = validate_search_overrides(
        getattr(args, "hp_search_space", ()), search_overrides or {},
    )
    searched = {dimension.name for dimension in dimensions}
    allowed = (set(declaration.defaults) | declaration.option_keys | DATA_OPTION_KEYS
               if declaration is not None else set(options))
    if native and method_name == "graphany_arxiv":
        allowed.add("graphany_variant")
    operational = {
        "nodepfn_use_subprocess", "nodepfn_subprocess_python", "nodepfn_subprocess_timeout_sec",
    }
    fixed = {
        key: value for key, value in vars(args).items()
        if value is not None and key in allowed and key not in searched and key not in EXECUTION_SETTING_KEYS
        and key not in operational
        and not key.endswith(("_path", "_dir", "_python", "_timeout_sec"))
        and not (native and key.endswith("_checkpoint_sha256"))
    }
    recipe = {
        "fixed": fixed,
        "search_space": [
            {key: value for key, value in asdict(dimension).items()
             if value is not None and not (key == "values" and not value)}
            for dimension in dimensions
        ],
    }
    if native and include_checkpoint:
        checkpoint = _checkpoint_identity(method_name, options)
        if checkpoint is not None:
            recipe["checkpoint"] = checkpoint
    return json.loads(json.dumps(recipe, allow_nan=False))


def candidate_parameters(parameters, *, search_names=None):
    """Keep observed search values, including inactive nulls, without filling defaults."""
    if parameters is None:
        return None
    return {key: value for key, value in parameters.items()
            if search_names is None or key in search_names}


def _checkpoint_identity(method_name, options):
    from .registry import get_method_spec

    if get_method_spec(method_name).family != "foundation":
        return None
    from .foundation import settings

    if method_name == "graphany_arxiv":
        preset = settings.GRAPHANY_VARIANTS["arxiv"]
        return {"sha256": options.get("graphany_checkpoint_sha256") or preset["sha256"]}
    prefix = {"gvt": "RGVT", "node4all": "NODE4ALL", "graphpfn": "GRAPHPFN",
              "g2tfm": "G2TFM", "nodepfn": "NODEPFN"}[method_name]
    option_prefix = "rgvt" if method_name == "gvt" else method_name
    digest_key = ("g2tfm_classifier_checkpoint_sha256" if method_name == "g2tfm"
                  else f"{option_prefix}_checkpoint_sha256")
    return {"sha256": options.get(digest_key) or getattr(settings, f"{prefix}_CHECKPOINT_SHA256")}
