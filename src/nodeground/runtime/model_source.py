"""Resolve registered and file-based models without changing their execution."""

import importlib.util
from importlib.machinery import PathFinder, SourceFileLoader
import hashlib
import inspect
import json
import os
import re
import sys
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path

from nodeground.models.registry import get_method_spec
from nodeground.integrity import sha256


class _ModelSourceLoader(SourceFileLoader):
    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)


class _ModelImports:
    """Keep adjacent imports with one model during sequential model calls."""

    active = None

    def __init__(self, root):
        self.root = root
        self.names = {path.stem if path.is_file() else path.name for path in root.iterdir()
                      if ((path.is_file() and path.suffix == ".py")
                          or (path.is_dir() and path.name not in {"__pycache__", "node_modules"}
                              and not (path / "pyvenv.cfg").is_file() and any(path.rglob("*.py"))))
                      and path.stem != "nodeground"
                      and (path.stem if path.is_file() else path.name).isidentifier()}
        self.modules = {}

    def _local(self, name):
        prefix = name.partition(".")[0]
        return prefix != "nodeground" and prefix in self.names

    def find_spec(self, fullname, path=None, target=None):
        if _ModelImports.active is not self or not self._local(fullname):
            return None
        spec = PathFinder.find_spec(fullname, path)
        if (spec is not None and isinstance(spec.loader, SourceFileLoader)
                and Path(spec.origin).suffix == ".py"
                and Path(spec.origin).is_relative_to(self.root)):
            spec.loader = _ModelSourceLoader(fullname, spec.origin)
            return spec
        return None

    def _capture(self):
        return {name: module for name, module in sys.modules.copy().items() if self._local(name)}

    def _restore(self, modules):
        for name in self._capture():
            del sys.modules[name]
        sys.modules.update(modules)

    @contextmanager
    def activate(self):
        previous_active = _ModelImports.active
        if previous_active is self:
            yield
            return
        if previous_active is not None:
            previous_active.modules = previous_active._capture()
        previous = self._capture()
        original_path = sys.path[:]
        self._restore(self.modules)
        sys.path.insert(0, str(self.root))
        sys.meta_path.insert(0, self)
        _ModelImports.active = self
        try:
            yield
        finally:
            self.modules = self._capture()
            self._restore(previous)
            if previous_active is not None:
                previous_active._restore(previous_active.modules)
            _ModelImports.active = previous_active
            sys.path[:] = original_path
            if self in sys.meta_path:
                sys.meta_path.remove(self)


def model_import_context(model_cls):
    imports = getattr(model_cls, "_nodeground_model_imports", None)
    return imports.activate() if imports is not None else nullcontext()


def _wrap_model_calls(model_cls, imports):
    signature = inspect.signature(model_cls)

    def scoped(function):
        @wraps(function)
        def call(*args, **kwargs):
            with imports.activate():
                return function(*args, **kwargs)
        return call

    names = ("__init__", "fit", "predict")
    if model_cls.__new__ is not object.__new__:
        names += ("__new__",)
    for name in names:
        member = inspect.getattr_static(model_cls, name)
        if isinstance(member, (staticmethod, classmethod)):
            setattr(model_cls, name, type(member)(scoped(member.__func__)))
        else:
            setattr(model_cls, name, scoped(member))
    model_cls.__signature__ = signature
    model_cls._nodeground_model_imports = imports


def model_source_fingerprint(entrypoint):
    """Identify a model's local Python sources for execution and resume checks."""
    root = Path(entrypoint.rsplit(":", 1)[0]).resolve(strict=True).parent
    files = {}
    for directory, folders, filenames in os.walk(root):
        base = Path(directory)
        folders[:] = sorted(folder for folder in folders
                            if folder not in {".git", "__pycache__", "node_modules"}
                            and not (base / folder / "pyvenv.cfg").is_file())
        for filename in sorted(filenames):
            path = base / filename
            if path.suffix == ".py" and path.is_file():
                files[path.relative_to(root).as_posix()] = sha256(path)
    return {"root": str(root), "files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def verify_model_source(options):
    if model_source_fingerprint(options["wrapper"]) != options["wrapper_source"]:
        raise RuntimeError("Model sources changed since the execution request")


def load_model_class(entrypoint, *, expected_sha256=None):
    try:
        filename, class_name = entrypoint.rsplit(":", 1)
    except (AttributeError, ValueError) as error:
        raise ValueError("Wrapper must be /path/to/model.py:Class") from error
    path = Path(filename).resolve(strict=True)
    if path.suffix != ".py" or not path.is_file():
        raise ValueError("Wrapper must reference a Python file")
    source = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(source).hexdigest() != expected_sha256:
        raise RuntimeError("Wrapper source differs from the execution request")
    module_name = "nodeground_user_model_" + hashlib.sha256(str(path).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Wrapper must reference a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    imports = _ModelImports(path.parent)
    with imports.activate():
        try:
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
        except ModuleNotFoundError as error:
            raise ValueError(
                f"Cannot import model {path}: missing dependency {error.name!r}. "
                "Install the model's dependencies in the Python environment running NodeGround."
            ) from error
    model_cls = getattr(module, class_name, None)
    if model_cls is None:
        raise ValueError(f"Model class {class_name!r} was not found in {path}")
    if not inspect.isclass(model_cls) or not all(
        callable(getattr(model_cls, name, None)) for name in ("fit", "predict")
    ):
        raise ValueError("Wrapper must be a class implementing fit(data, context) and predict(data, context)")
    if inspect.isabstract(model_cls):
        missing = ", ".join(sorted(model_cls.__abstractmethods__))
        raise ValueError(f"Model class {class_name!r} is abstract; implement: {missing}")
    for name in ("fit", "predict"):
        member = inspect.getattr_static(model_cls, name)
        function = getattr(model_cls, name)
        arguments = (None, None) if isinstance(member, (staticmethod, classmethod)) else (None, None, None)
        try:
            inspect.signature(function).bind(*arguments)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Model {class_name}.{name} must accept (data, context)") from error
    # A re-exported class can belong to a shared dependency; keep that class intact.
    if model_cls.__module__ != spec.name:
        model_cls = type(model_cls.__name__, (model_cls,), {"__module__": spec.name})
        setattr(module, class_name, model_cls)
    _wrap_model_calls(model_cls, imports)
    return model_cls


def variant_names(family, search_budget):
    if family == "foundation":
        return ["canonical"]
    return ["default", "hp_tuned"] if search_budget > 1 else ["default"]


def model_info(options):
    if "model" in options:
        return options["model"]
    spec = get_method_spec(options["method"])
    return {
        "method": spec.canonical_name,
        "display_name": spec.display_name,
        "family": spec.family,
        "source": "native",
        "variants": variant_names(spec.family, options["search_budget"]),
    }


def external_model(wrapper, *, method, name, family, variant, search_budget):
    if not isinstance(method, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", method):
        raise ValueError("Wrapper method must be a model ID")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Wrapper requires a display name")
    try:
        get_method_spec(method)
    except ValueError:
        pass
    else:
        raise ValueError(f"Model ID {method!r} is reserved for a built-in model; choose a new --method ID")
    try:
        filename, class_name = wrapper.rsplit(":", 1)
    except (AttributeError, ValueError) as error:
        raise ValueError("Wrapper must be /path/to/model.py:Class") from error
    path = Path(filename).resolve(strict=True)
    digest = sha256(path)
    entrypoint = f"{path}:{class_name}"
    model_cls = load_model_class(entrypoint, expected_sha256=digest)
    declared_family = getattr(model_cls, "method_family", None)
    if declared_family is not None and declared_family not in {"foundation", "supervised"}:
        raise ValueError("Model method_family must be foundation or supervised")
    if family is not None and declared_family is not None and family != declared_family:
        raise ValueError(f"--family {family} conflicts with the model's method_family={declared_family!r}")
    family = declared_family if family is None else family
    if family not in {"foundation", "supervised"}:
        raise ValueError("Model must declare method_family or supply --family foundation|supervised")
    settings = getattr(model_cls, "settings", None)
    if settings is None and search_budget != 1:
        raise ValueError("Shared search requires model settings; an internal search can return FitReport")
    if variant is not None:
        if search_budget != 1:
            raise ValueError("Explicit variants require --search-budget 1; shared search determines variants")
        variants = [variant]
    elif settings is not None:
        variants = variant_names(family, search_budget)
    else:
        variants = ["canonical" if family == "foundation" else "default"]
    allowed = {"canonical"} if family == "foundation" else {"default", "hp_tuned"}
    if not set(variants) <= allowed:
        raise ValueError("Variant does not match the model family")
    return {
        "wrapper": entrypoint,
        "wrapper_sha256": digest,
        "wrapper_source": model_source_fingerprint(entrypoint),
        "model": {"method": method, "display_name": name, "family": family,
                  "source": "user", "variants": variants},
    }
