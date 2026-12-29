"""Reporting metadata from the model registry, plus named user experiments."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from nodeground.models.registry import family_label as family_label  # noqa: PLC0414
from nodeground.models.registry import get_method_specs


@dataclass(frozen=True)
class Method:
    method: str
    display_name: str
    family: str

_CUSTOM_METHODS: ContextVar[dict[str, Method]] = ContextVar("report_methods", default={})


@contextmanager
def method_context():
    """Isolate the model labels registered by one report invocation."""
    token = _CUSTOM_METHODS.set({})
    try:
        yield
    finally:
        _CUSTOM_METHODS.reset(token)


def _builtins():
    return tuple(Method(spec.canonical_name, spec.display_name, spec.family)
                 for spec in get_method_specs())

def register(method, name, family):
    family_label(family)
    value = Method(method, name, family)
    entries = {entry.method: entry for entry in presentations()}
    if method in entries and entries[method] != value:
        raise ValueError(f"Conflicting method identity: {method}")
    if any(entry.display_name == name and entry.method != method for entry in entries.values()):
        raise ValueError(f"Duplicate display name: {name}")
    if method not in {entry.method for entry in _builtins()}:
        _CUSTOM_METHODS.set({**_CUSTOM_METHODS.get(), method: value})

def display_name(method):
    entries = {entry.method: entry for entry in presentations()}
    return entries[method].display_name if method in entries else method

def presentation_for_method(method):
    return {entry.method: entry for entry in presentations()}[method]

def presentations():
    return (*_builtins(), *_CUSTOM_METHODS.get().values())

def method_keys():
    return tuple(entry.method for entry in presentations())
