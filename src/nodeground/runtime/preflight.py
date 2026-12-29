"""Validate model declarations and run settings before creating execution outputs."""

import inspect
import math
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace

from nodeground.data.spec import DATA_OPTION_KEYS
from nodeground.integrations.configuration import load_external_env
from nodeground.models.registry import get_method_spec
from nodeground.models.settings import MethodSettings, apply_method_settings, settings_for_method
from nodeground.paths import INTEGRATIONS_CONFIG_ROOT

from .hparam_search import EXECUTION_SETTING_KEYS, SearchDimension
from .model_source import load_model_class, model_import_context


def validate_search_overrides(dimensions, overrides):
    """Resolve and validate ordered dimensions without drawing random candidates."""
    dimensions = tuple(dimensions)
    if any(not isinstance(dim, SearchDimension) for dim in dimensions):
        raise ValueError("Search space must contain SearchDimension declarations")
    names = [dim.name for dim in dimensions]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("Search dimensions must have distinct, nonempty names")
    if not isinstance(overrides, dict):
        raise ValueError("Search overrides must name existing search dimensions")
    protected = (set(names) | set(overrides)) & EXECUTION_SETTING_KEYS
    if protected:
        raise ValueError(f"Search cannot override execution settings: {sorted(protected)}")
    if set(overrides) - set(names):
        raise ValueError("Search overrides must name existing search dimensions")
    resolved = {dim.name: dim for dim in dimensions}
    for name, definition in overrides.items():
        if not isinstance(definition, dict) or set(definition) - {"kind", "values", "low", "high"} or "kind" not in definition:
            raise ValueError(f"Invalid search definition for {name}: use kind, values, low and high")
        resolved[name] = SearchDimension(name=name, **definition)
    for dim in resolved.values():
        kind = str(dim.kind).strip().lower()
        if kind == "choice":
            if isinstance(dim.values, (str, bytes)) or not isinstance(dim.values, Sequence) or not dim.values:
                raise ValueError(f"Search dimension {dim.name!r} requires nonempty choice values")
        elif kind in {"uniform", "loguniform", "randint"}:
            try:
                low, high = float(dim.low), float(dim.high)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Search dimension {dim.name!r} requires numeric low/high") from error
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise ValueError(f"Search dimension {dim.name!r} requires finite low <= high")
            if kind == "loguniform" and low <= 0:
                raise ValueError(f"Search dimension {dim.name!r} requires positive loguniform bounds")
            if kind == "randint" and (not low.is_integer() or not high.is_integer()):
                raise ValueError(f"Search dimension {dim.name!r} requires integer randint bounds")
        else:
            raise ValueError(f"Unsupported search dimension kind {dim.kind!r}")
        resolved[dim.name] = replace(dim, kind=kind)
    return tuple(resolved.values())


def preflight_native_class(method):
    """Import a registered class without constructing it or loading its assets."""
    try:
        model_cls = get_method_spec(method).load_method_cls()
    except ModuleNotFoundError as error:
        if error.name is None or error.name == "nodeground" or error.name.startswith("nodeground."):
            raise
        extra = "graphany" if error.name == "omegaconf" else "benchmark"
        raise ValueError(
            f"Cannot load {method}: missing dependency {error.name!r}. "
            f"Install the {extra} dependencies (uv sync --locked --extra {extra})."
        ) from error
    if inspect.isabstract(model_cls):
        raise ValueError(f"Registered model {method} is abstract")
    return model_cls


def resolve_model_config(method, model_cls, options):
    """Use declared defaults and supplied options for one constructor configuration."""
    settings = getattr(model_cls, "settings", None)
    resolved = SimpleNamespace(**options)
    if settings is not None:
        if not isinstance(settings, MethodSettings):
            raise ValueError("Model settings must be a MethodSettings declaration")
        protected = set(settings.defaults) & EXECUTION_SETTING_KEYS
        if protected:
            raise ValueError(f"Model defaults cannot override execution settings: {sorted(protected)}")
        settings.validate_options(options, method_name=method, additional_keys=DATA_OPTION_KEYS)
        settings.apply_defaults(resolved)
    config = vars(resolved)
    try:
        inspect.signature(model_cls).bind(**config)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Model constructor cannot accept these settings for {method}: {error}") from error
    return config


def validate_model_settings(method, *, options, search_overrides, model_cls=None, execution_args=None):
    """Check accepted keys and effective search declarations, without construction."""
    if model_cls is None:
        settings = settings_for_method(method)
        args = SimpleNamespace(**{**(execution_args or {}), **options, "method": method})
        settings.validate_options(options, method_name=method, additional_keys=DATA_OPTION_KEYS)
        for key, value in options.items():
            default = settings.defaults.get(key)
            if value is not None and type(default) in {int, float}:
                try:
                    if not math.isfinite(float(value)):
                        raise ValueError("must be finite")
                    type(default)(value)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"Invalid numeric setting {key!r} for {method}: {value!r}") from error
        try:
            apply_method_settings(method, args)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid settings for {method}: {error}") from error
    else:
        settings = getattr(model_cls, "settings", None)
        options = resolve_model_config(method, model_cls, options)
        if settings is None:
            if search_overrides:
                raise ValueError("Shared search overrides require model settings")
            return SimpleNamespace(**{**(execution_args or {}), **options, "method": method})
        args = SimpleNamespace(**{**(execution_args or {}), **options, "method": method})
        with model_import_context(model_cls):
            settings.apply(args)
    args.hp_search_space = validate_search_overrides(args.hp_search_space, search_overrides)
    if model_cls is None:
        choice_dimension = {"graphpfn": "graphpfn_pca_dim", "gvt": "rgvt_depth"}.get(method)
        if choice_dimension is not None and any(
            dim.name == choice_dimension and dim.kind != "choice" for dim in args.hp_search_space
        ):
            raise ValueError(f"{method} search dimension {choice_dimension!r} requires kind='choice'")
    return args


def preflight_models(methods, config, *, wrapper=None, wrapper_sha256=None, contexts=()):
    model_cls = load_model_class(wrapper, expected_sha256=wrapper_sha256) if wrapper else None
    contexts = tuple(contexts) or ({},)
    for method in methods:
        options = {**config.get("common", {}), **config.get("methods", {}).get(method, {})}
        settings = getattr(model_cls, "settings", None) if model_cls is not None else settings_for_method(method)
        if settings is not None and not isinstance(settings, MethodSettings):
            raise ValueError("Model settings must be a MethodSettings declaration")
        selected_contexts = contexts if settings is not None and callable(settings.search_space) else contexts[:1]
        for context in selected_contexts:
            validate_model_settings(method, options=options,
                                    search_overrides=config.get("search_spaces", {}).get(method, {}),
                                    model_cls=model_cls, execution_args=context)
        if model_cls is None:
            if method in {"graphpfn", "g2tfm"}:
                from nodeground.models.foundation.external import configured_device

                prefix = method.upper()
                env = load_external_env(
                    prefix=prefix, service_name=get_method_spec(method).display_name,
                    default_env_path=INTEGRATIONS_CONFIG_ROOT / f"{method}.env",
                )
                configured_device(env, environment_key=f"{prefix}_DEVICE",
                                  run_device=contexts[0].get("device", "cpu"))
            preflight_native_class(method)
