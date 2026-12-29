"""Read-only model readiness checks; never resolve or download model assets."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from nodeground.integrations.configuration import configured_path, load_external_env
from nodeground.integrations import graphpfn_checkpoints
from nodeground.integrity import sha256
from nodeground.models.foundation import settings as foundation
from nodeground.models.registry import get_method_spec
from nodeground.paths import FOUNDATION_CACHE_ROOT, INTEGRATIONS_CONFIG_ROOT, PACKAGE_ROOT

from .preflight import validate_model_settings


def _record(name, status, message, *, required=True, **details):
    return {"name": name, "status": status, "required": required, "message": message, **details}


def _probe_imports(python, modules, *, cwd=None, pythonpath=(), versions=None):
    code = (
        "import importlib, importlib.metadata, json\n"
        f"modules = {list(modules)!r}\n"
        "errors = []\n"
        "for name in modules:\n"
        "    try: importlib.import_module(name)\n"
        "    except (ImportError, OSError) as error: errors.append(f'{name}: {type(error).__name__}: {error}')\n"
        f"versions = {dict(versions or {})!r}\n"
        "for name, expected in versions.items():\n"
        "    try:\n"
        "        actual = importlib.metadata.version(name)\n"
        "        if actual != expected: errors.append(f'{name}: expected {expected}, got {actual}')\n"
        "    except importlib.metadata.PackageNotFoundError as error: errors.append(str(error))\n"
        "print(json.dumps({'errors': errors}))\n"
    )
    env = os.environ.copy()
    paths = [str(PACKAGE_ROOT.parent), *map(str, pythonpath)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    try:
        completed = subprocess.run([str(python), "-B", "-c", code], cwd=cwd, env=env,
                                   capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return _record("imports", "missing", f"Import probe could not run: {error}")
    if completed.returncode:
        detail = (completed.stderr or completed.stdout)[-4000:].strip()
        return _record("imports", "missing", f"Import probe exited {completed.returncode}: {detail}")
    errors = json.loads(completed.stdout.splitlines()[-1])["errors"]
    return _record("imports", "missing" if errors else "ready",
                   "; ".join(errors) if errors else "Required modules imported successfully.",
                   modules=list(modules))


def _find_source(root, alternatives):
    if root is None or not root.is_dir():
        return None
    for candidate in (root, *sorted(path for path in root.iterdir() if path.is_dir())):
        for required in alternatives:
            if all((candidate / name).is_file() for name in required):
                return candidate
    return None


def _checkpoint(method, args, env):
    if method == "graphany_arxiv":
        spec = foundation.GRAPHANY_VARIANTS[args.graphany_variant]
        cache_name, prefix = "graphany", "graphany"
        file_name, expected = spec["file_name"], spec["sha256"]
    else:
        prefix = {"gvt": "rgvt", "g2tfm": "g2tfm_classifier"}.get(method, method)
        constant = "RGVT" if method == "gvt" else method.upper()
        cache_name = method
        file_name = getattr(foundation, f"{constant}_CHECKPOINT_FILE")
        expected = getattr(foundation, f"{constant}_CHECKPOINT_SHA256")
    expected = getattr(args, f"{prefix}_checkpoint_sha256", None) or expected
    explicit = getattr(args, f"{prefix}_checkpoint_path", None)
    env_key = {"graphpfn": "GRAPHPFN_CHECKPOINT_PATH", "g2tfm": "G2TFM_CLASSIFIER_CHECKPOINT_PATH"}.get(method)
    explicit = explicit or env.get(env_key)
    local_root = getattr(args, "foundation_checkpoint_dir", None)
    local = Path(local_root) / cache_name / file_name if local_root else None
    cache_key = "g2tfm_checkpoint_cache_dir" if method == "g2tfm" else f"{prefix}_checkpoint_cache_dir"
    cache = Path(getattr(args, cache_key, None) or FOUNDATION_CACHE_ROOT / cache_name / "checkpoints")
    if explicit:
        path = Path(explicit).expanduser() if method in {"graphpfn", "g2tfm"} else Path(explicit)
    else:
        path = local if local is not None and local.exists() else cache / file_name
    details = {"path": str(path), "expected_sha256": expected}
    if not path.is_file():
        return _record("checkpoint", "missing", "Local checkpoint is absent; check does not download it.", **details)
    actual = sha256(path)
    return _record("checkpoint", "ready" if not expected or actual == expected else "missing",
                   "Local checkpoint verified." if not expected or actual == expected else "Checkpoint checksum mismatch; file was left unchanged.",
                   sha256=actual, **details)


def _graphpfn_base_checkpoint(source):
    pins = graphpfn_checkpoints
    details = {"repository": pins.LIMIX_REPOSITORY, "revision": pins.LIMIX_REVISION,
               "filename": pins.LIMIX_FILENAME, "expected_sha256": pins.LIMIX_SHA256}
    path = source / "checkpoints" / pins.LIMIX_FILENAME if source else None
    if path is None or not path.is_file():
        try:
            from huggingface_hub import try_to_load_from_cache
        except ModuleNotFoundError:
            return _record("base_checkpoint", "not_checked", "Local source checkpoint absent; install the hub extra to inspect the pinned HF cache.",
                           path=str(path) if path else None, **details)
        cached = try_to_load_from_cache(pins.LIMIX_REPOSITORY, pins.LIMIX_FILENAME, revision=pins.LIMIX_REVISION)
        if not isinstance(cached, str):
            return _record("base_checkpoint", "missing", "LimiX base weights absent from source/checkpoints and the pinned local HF cache; check does not download them.",
                           path=str(path) if path else None, **details)
        path = Path(cached)
    actual = sha256(path)
    return _record("base_checkpoint", "ready" if actual == pins.LIMIX_SHA256 else "missing",
                   "LimiX base weights verified." if actual == pins.LIMIX_SHA256 else "LimiX checksum mismatch; file was left unchanged.",
                   path=str(path), sha256=actual, **details)


def check_method(method, *, config=None, run_import_check=True):
    """Describe local readiness without training, inference, downloads or writes."""
    spec = get_method_spec(method)
    config = {} if config is None else config
    if (not isinstance(config, dict) or set(config) - {"common", "methods", "search_spaces"}
            or any(not isinstance(config.get(key, {}), dict) for key in ("common", "methods", "search_spaces"))):
        raise ValueError("Config must contain common, methods and/or search_spaces dictionaries")
    if not isinstance(config.get("methods", {}).get(method, {}), dict):
        raise ValueError(f"Config settings for {method} must be a dictionary")
    options = {**config.get("common", {}), **config.get("methods", {}).get(method, {})}
    args = validate_model_settings(method, options=options,
                                  search_overrides=config.get("search_spaces", {}).get(method, {}))
    checks = [_record("settings", "ready", "Settings and ordered search definitions are valid.")]
    env, env_error = {}, None
    if method in {"graphpfn", "g2tfm"}:
        prefix = method.upper()
        try:
            env = load_external_env(prefix=prefix, service_name=spec.display_name,
                                    default_env_path=INTEGRATIONS_CONFIG_ROOT / f"{method}.env")
        except (RuntimeError, OSError) as error:
            env_error = str(error)
        python = configured_path(args, env, argument=f"{method}_python_path", environment_key=f"{prefix}_PYTHON")
        source = configured_path(args, env, argument=f"{method}_source_path", environment_key=f"{prefix}_SOURCE_DIR")
        alternatives = (("src/graphpfn/__init__.py", "pyproject.toml"),) if method == "graphpfn" else (("bin/g2t_tabpfnv2.py", "lib/graph/data.py", "pyproject.toml"),)
        source = _find_source(source, alternatives)
        pythonpath = [source / "src"] if source is not None and method == "graphpfn" else [source] if source else []
        modules = sorted(getattr(foundation, f"{prefix}_REQUIRED_IMPORTS"))
        versions = {"graphpfn": foundation.GRAPHPFN_PACKAGE_VERSION} if method == "graphpfn" else {}
        checks.append(_record("source", "ready" if source else "missing",
                              "External source tree found." if source else f"Set {prefix}_SOURCE_DIR or {method}_source_path.", path=str(source) if source else None))
    elif method == "nodepfn":
        use_subprocess = args.nodepfn_use_subprocess
        if isinstance(use_subprocess, (int, float)):
            use_subprocess = bool(use_subprocess)
        elif not isinstance(use_subprocess, bool):
            use_subprocess = str(use_subprocess).strip().lower() in {"1", "true", "yes", "on"}
        configured_python = str((args.nodepfn_subprocess_python or sys.executable) if use_subprocess else sys.executable)
        python = Path(shutil.which(configured_python) or configured_python).expanduser()
        source_cache = Path(getattr(args, "nodepfn_source_cache_dir", None) or FOUNDATION_CACHE_ROOT / "nodepfn" / "source")
        source_path = Path(getattr(args, "nodepfn_source_path", None) or source_cache / foundation.NODEPFN_TAG / "repo")
        source = _find_source(source_path, (("nodepfn/scripts/transformer_prediction_interface.py",), ("scripts/transformer_prediction_interface.py",)))
        pythonroot = source / "nodepfn" if source and (source / "nodepfn/scripts/transformer_prediction_interface.py").is_file() else source
        pythonpath = [pythonroot] if pythonroot else []
        modules = ["torch", "torch_geometric", "ConfigSpace", "scripts.transformer_prediction_interface"]
        versions = {}
        checks.append(_record("source", "ready" if source else "missing",
                              "Official NodePFN source tree found." if source else "NodePFN source is absent; configure nodepfn_source_path or run to populate its source cache.",
                              path=str(source or source_path)))
    else:
        python, source, pythonpath, versions = Path(sys.executable), None, [], {}
        modules = [spec.import_path]
        if method == "graphany_arxiv":
            modules.append("omegaconf")
        checks.append(_record("source", "ready", "Adapter source is installed with NodeGround.", required=False,
                              module=spec.import_path))
    executable = python is not None and python.is_file() and os.access(python, os.X_OK)
    checks.append(_record("environment", "ready" if executable and not env_error else "missing",
                          env_error or ("Python is executable." if executable else "Configure an executable Python for this model."),
                          python=str(python) if python else None,
                          host_python=sys.executable,
                          env_file=env.get(f"_{method.upper()}_ENV_FILE")))
    if spec.family == "foundation":
        checkpoint = _checkpoint(method, args, env)
        if method == "graphpfn":
            base = _graphpfn_base_checkpoint(source)
            checkpoint["base_checkpoint"] = base
            if checkpoint["status"] == "ready" and base["status"] != "ready":
                checkpoint["status"] = base["status"]
                checkpoint["message"] = base["message"]
        checks.append(checkpoint)
    else:
        checks.append(_record("checkpoint", "not_checked", "No pretrained checkpoint is required.", required=False))
    external_ready = source is not None or method not in {"graphpfn", "g2tfm", "nodepfn"}
    if run_import_check and executable and external_ready and not env_error:
        probe = _probe_imports(python, modules, cwd=source, pythonpath=pythonpath, versions=versions)
        if method in {"graphpfn", "g2tfm", "nodepfn"}:
            host_probe = _probe_imports(sys.executable, [spec.import_path])
            probe["host_imports"] = host_probe
            if host_probe["status"] == "missing":
                probe["status"] = "missing"
                probe["message"] += " Host environment: " + host_probe["message"]
        checks.append(probe)
    else:
        checks.append(_record("imports", "not_checked",
                              "Import probe disabled." if not run_import_check else "Import probe requires a valid Python and source configuration."))
    missing = any(check["status"] == "missing" for check in checks if check["required"])
    unchecked = any(check["status"] == "not_checked" for check in checks if check["required"])
    return {"method": method, "family": spec.family, "status": "missing" if missing else "not_checked" if unchecked else "ready",
            "ok": not missing, "checks": checks,
            "scope": "Local settings, executable paths, checkpoint bytes and bounded imports only; no downloads, training or inference."}
