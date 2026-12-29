"""Run the released model implementations in isolated, resumable experiment cells."""

import errno
import hashlib
import json
import os
import re
import subprocess
import sys
import shutil
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path

from nodeground.models.registry import family_label, get_method_spec, get_method_specs
from nodeground.package import load_package, write_package
from nodeground.paths import PACKAGE_ROOT
from nodeground.integrity import sha256, write_artifact_manifest
from nodeground.protocol import RATIOS, protocol

from .model_source import external_model, model_info, verify_model_source

class RunExecutionError(RuntimeError):
    """A worker stopped before completing its cell; details are in its log."""


def _write_json(path, payload, *, checksum=False):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if checksum:
        # Publish the checksum first so a new cell is verifiable even before the next export.
        path.with_suffix(".sha256").write_text(sha256(temporary) + "\n")
    temporary.replace(path)


@contextmanager
def _output_lock(output):
    """Hold one writer per resolved output path, including active POSIX workers."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.parent / f".{output.name}.nodeground.lock"
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                raise ValueError(f"Output is already running: {output}") from error
            try:
                yield None
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Output is already running: {output}") from error
            # Closing releases ownership after the last inherited worker FD closes.
            # Keep the sidecar inode so concurrent attempts always lock the same file.
            yield stream.fileno()


def _validate_output(output, options):
    if not output.exists():
        return
    if not output.is_dir():
        raise ValueError("Output must be a directory")
    manifest = output / "run.json"
    if not manifest.exists() and not manifest.is_symlink():
        if any(output.iterdir()):
            raise ValueError("Output is not a NodeGround run. Use a new or empty output directory.")
        return
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Output is not a NodeGround run: run.json must be a regular file")
    try:
        recorded = json.loads(manifest.read_text())
    except (ValueError, UnicodeError) as error:
        raise ValueError("Output is not a NodeGround run: invalid run.json") from error
    if recorded != options:
        raise ValueError("Output belongs to different code/settings. Use a new output directory.")
    _verify_completed_cells(output, options)


def _verify_completed_cells(output, options):
    """Check saved observations before rebuilding derived tables on resume."""
    manifest = output / "experiment.json"
    if not manifest.exists():
        if any((output / "cells").rglob("cell.json")):
            raise ValueError("Cannot verify completed cells: experiment.json is missing")
        return
    try:
        metadata = json.loads(manifest.read_text())
        if (metadata["schema_version"] != "nodeground.experiment.v1"
                or metadata["run"] != options or not isinstance(metadata["artifacts"], dict)):
            raise ValueError("Invalid experiment inventory")
        records = metadata["artifacts"]

        def matches(path, record):
            return (path.is_file() and path.stat().st_size == record["size_bytes"]
                    and sha256(path) == record["sha256"])

        for path in (output / "cells").glob("*/cell.json"):
            if str(path.relative_to(output)) not in records:
                receipt = path.with_suffix(".sha256")
                if not receipt.is_file() or receipt.read_text().strip() != sha256(path):
                    raise ValueError(f"Completed cell checksum mismatch: {path}")

        for name, record in records.items():
            relative = Path(name)
            if relative.name != "cell.json":
                continue
            if (relative.is_absolute() or ".." in relative.parts
                    or relative.parts[0] != "cells"):
                raise ValueError("Invalid completed cell path")
            path = output / relative
            if matches(path, record):
                continue
            # A retry can archive the old observation before the next export.
            if len(relative.parts) == 3 and not path.exists() and any(
                str(archived.relative_to(output)) not in records and matches(archived, record)
                and any(row["status"] != "ok"
                        for row in json.loads(archived.read_text())["results"])
                for archived in path.parent.glob("attempts/*/cell.json")
            ):
                continue
            raise ValueError(f"Completed cell checksum mismatch: {name}")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot resume run: {error}") from error


def source_fingerprint():
    """Pin execution code and benchmark definitions independently of the report renderer."""
    files = {}
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative = path.relative_to(PACKAGE_ROOT)
        if relative.parts[0] in {"reporting", "report.py", "cli.py", "audit.py", "cache.py",
                                 "analysis.py", "statistics.py", "resources.py", "results.py"}:
            continue
        files[str(relative)] = sha256(path)
    for path in [PACKAGE_ROOT / "reference/protocol.json",
                 *sorted((PACKAGE_ROOT / "benchmarks").rglob("*.json"))]:
        files[str(path.relative_to(PACKAGE_ROOT))] = sha256(path)
    return {
        "files": files,
        "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    }


def list_methods(method=None):
    """Read model identities and settings without importing model implementations."""
    if method is None:
        return [
            {"method": s.canonical_name, "display_name": s.display_name,
             "family": s.family, "family_label": family_label(s.family),
             "description": s.description}
            for s in get_method_specs()
        ]
    from nodeground.models.settings import inspect_method_settings
    spec = get_method_spec(method)
    return {
        "method": spec.canonical_name,
        "display_name": spec.display_name,
        "family": spec.family,
        "family_label": family_label(spec.family),
        **inspect_method_settings(spec.canonical_name),
    }


def _package_request(options):
    indices = list(protocol()["aggregation"]["indices_by_mode"][options["mode"]])
    return {
        "search_budgets": {method: options["search_budget"] for method in options["methods"]},
        "scope": {
            "methods": options["methods"], "datasets": options["datasets"],
            "ratios": options["ratios"], "indices": indices,
            "variants": {
                method: model_info({**options, "method": method})["variants"]
                for method in options["methods"]
            },
        },
    }


def _export(cells, output):
    rows, trials = [], []
    paths = [p for p in cells.rglob("*") if p.is_file() and ".pending" not in p.name]
    completed = list(cells.glob("*/cell.json"))
    for path in sorted(completed):
        payload = json.loads(path.read_text())
        rows.extend(payload["results"])
        trials.extend(payload["trials"])
    options = json.loads((output / "run.json").read_text())
    request = _package_request(options)
    scope = request["scope"]
    multiplier = len(scope["datasets"]) * len(scope["ratios"]) * len(scope["indices"])
    expected_cells = len(scope["methods"]) * multiplier
    expected_results = sum(len(v) for v in scope["variants"].values()) * multiplier
    status = "complete" if len(completed) == expected_cells and len(rows) == expected_results else "partial"
    counts = {"completed_cells": len(completed), "expected_cells": expected_cells,
              "final_rows": len(rows), "trial_rows": len(trials)}
    write_package(
        output, rows, trials, experiment_id=options["experiment"], request=request,
        status=status, metadata={"method_settings": options["method_settings"]},
    )
    paths.extend(output / name for name in ("manifest.json", "results.parquet", "trials.parquet", "run.json"))
    write_artifact_manifest(
        output, "experiment.json",
        {"schema_version": "nodeground.experiment.v1", "run": options, **counts,
         "status": status, "scope": "Observed local executions in the common package schema."},
        paths,
    )


def _print_run_summary(cells, output, expected_cells):
    package = load_package(output, require_complete=True)
    recorded = sorted(cells.glob("*/cell.json"))
    statuses = Counter(package.results.status)
    failed_logs = []
    for path in recorded:
        rows = json.loads(path.read_text())["results"]
        if any(row["status"] != "ok" for row in rows):
            failed_logs.append(path.parent / "execution.log")
    coverage = package.manifest["status"]
    print(f"Recorded {len(recorded)}/{expected_cells} cells ({coverage} coverage).", flush=True)
    print("Result rows: " + (", ".join(f"{status}={count}" for status, count in sorted(statuses.items()))
                            or "none"), flush=True)
    if failed_logs:
        print(f"Cells with failed results: {len(failed_logs)}. Failure logs:", flush=True)
        for path in failed_logs[:5]:
            print(f"  {path}", flush=True)
        if len(failed_logs) > 5:
            print(f"  {len(failed_logs) - 5} more under {cells}", flush=True)
    print(f"Result package: {output}", flush=True)
    print(f"Verified {package.manifest['schema_version']}: "
          f"{len(package.results)} results, {len(package.trials)} trials.", flush=True)


def run(
    *,
    methods=None,
    wrapper=None,
    method=None,
    name=None,
    family=None,
    variant=None,
    output,
    experiment,
    mode="lite",
    datasets=None,
    ratios=None,
    device="cpu",
    search_budget=1,
    config=None,
    retry_failures=False,
):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", experiment):
        raise ValueError("Experiment ID must contain letters, digits, underscores or hyphens")
    if bool(methods) == bool(wrapper):
        raise ValueError("Select either registered methods or a wrapper")
    external = {}
    if wrapper:
        external = external_model(
            wrapper, method=method, name=name, family=family, variant=variant,
            search_budget=int(search_budget),
        )
        methods = [method]
    else:
        if any(value is not None for value in (method, name, family, variant)):
            raise ValueError("method, name, family and variant apply only to wrappers")
        methods = [get_method_spec(m).canonical_name for m in methods]
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Select distinct methods")
    if mode not in {"lite", "full"}:
        raise ValueError("mode must be lite or full")
    datasets = list(protocol()["datasets"] if datasets is None else datasets)
    ratios = list(RATIOS if ratios is None else ratios)
    if (
        not datasets
        or len(set(datasets)) != len(datasets)
        or not set(datasets) <= set(protocol()["datasets"])
    ):
        raise ValueError("Unknown, empty or duplicate dataset selection")
    if not ratios or len(set(ratios)) != len(ratios) or not set(ratios) <= set(RATIOS):
        raise ValueError("Unknown, empty or duplicate label ratio selection")
    if int(search_budget) < 1:
        raise ValueError("Search budget must be >= 1 (1 means default only)")
    config = {} if config is None else config
    if not isinstance(config, dict):
        raise ValueError("Config must be a dictionary")
    if set(config) - {"common", "methods", "search_spaces"} or not isinstance(
        config.get("common", {}), dict
    ):
        raise ValueError("Config must contain common, methods and/or search_spaces dictionaries")
    if not isinstance(config.get("methods", {}), dict) or set(config.get("methods", {})) - set(
        methods
    ):
        raise ValueError("Config method keys must match selected canonical IDs")
    if not isinstance(config.get("search_spaces", {}), dict) or set(
        config.get("search_spaces", {})
    ) - set(methods):
        raise ValueError("Search space keys must match selected canonical IDs")
    from .preflight import EXECUTION_SETTING_KEYS, preflight_models

    for settings in [config.get("common", {}), *config.get("methods", {}).values()]:
        if not isinstance(settings, dict) or set(settings) & EXECUTION_SETTING_KEYS:
            raise ValueError(
                "Config cannot override the execution identity, split or search budget"
            )
    contexts = [
        {"dataset": dataset, "label_ratio": ratio, "index": index,
         "train_ratio": RATIOS[ratio][0], "val_ratio": RATIOS[ratio][1], "test_ratio": RATIOS[ratio][2],
         "device": device, "hp_search_budget": int(search_budget)}
        for dataset in datasets for ratio in ratios
        for index in protocol()["aggregation"]["indices_by_mode"][mode]
    ]
    preflight_models(methods, config, wrapper=external.get("wrapper"),
                     wrapper_sha256=external.get("wrapper_sha256"), contexts=contexts)
    if wrapper:
        verify_model_source(external)
    from nodeground.models.settings import method_recipe

    model_settings = None
    recipe_context = nullcontext()
    if wrapper:
        from .model_source import load_model_class, model_import_context

        model_cls = load_model_class(
            external["wrapper"], expected_sha256=external["wrapper_sha256"],
        )
        model_settings = getattr(model_cls, "settings", None)
        recipe_context = model_import_context(model_cls)
    with recipe_context:
        method_settings = {}
        for method in methods:
            for context in contexts:
                recipe = method_recipe(
                    method,
                    options={**config.get("common", {}), **config.get("methods", {}).get(method, {})},
                    search_overrides=config.get("search_spaces", {}).get(method, {}),
                    native=not bool(wrapper), model_settings=model_settings, context=context,
                )
                if method in method_settings and method_settings[method] != recipe:
                    raise ValueError(
                        f"{method} settings vary across datasets, ratios or indices. "
                        "Use separate experiments for dataset-dependent method settings."
                    )
                method_settings[method] = recipe
    output = Path(output).resolve()
    options = {
        "experiment": experiment,
        "methods": methods,
        "datasets": datasets,
        "ratios": ratios,
        "mode": mode,
        "device": device,
        "search_budget": int(search_budget),
        "config": config,
        "method_settings": method_settings,
        "source": source_fingerprint(),
        **external,
    }
    worker_env = os.environ.copy()
    package_directory = str(PACKAGE_ROOT.parent)
    pythonpath = worker_env.get("PYTHONPATH")
    worker_env["PYTHONPATH"] = package_directory + (os.pathsep + pythonpath if pythonpath else "")
    scope = _package_request(options)["scope"]
    multiplier = len(datasets) * len(ratios) * len(scope["indices"])
    dataset_scope = ",".join(datasets) if len(datasets) <= 5 else f"{len(datasets)} datasets"
    print(
        f"Run scope: models={','.join(methods)}; datasets={dataset_scope}; "
        f"ratios={','.join(ratios)}; indices={scope['indices']} ({mode}); "
        f"{len(methods) * multiplier} cells, "
        f"{sum(map(len, scope['variants'].values())) * multiplier} result rows; "
        f"device={device}, candidate budget={int(search_budget)} per cell.", flush=True,
    )
    with _output_lock(output) as lock_fd:
        _validate_output(output, options)
        if "deezer" in datasets and not (output / "run.json").exists():
            from nodeground.data.dataset_artifacts import DatasetArtifactError, open_deezer_file

            try:
                open_deezer_file().close()
            except DatasetArtifactError as error:
                raise RunExecutionError(str(error)) from error
        output.mkdir(parents=True, exist_ok=True)
        manifest = output / "run.json"
        _write_json(manifest, options)
        cells = output / "cells"
        cells.mkdir(exist_ok=True)
        _export(cells, output)
        completed = 0
        last_export = 0
        for method in methods:
            for ratio in ratios:
                for dataset in datasets:
                    for index in scope["indices"]:
                        directory = cells / f"{method}--{ratio}--{dataset}--{index}"
                        directory.mkdir(exist_ok=True)
                        destination = directory / "cell.json"
                        if destination.exists():
                            payload = json.loads(destination.read_text())
                            if not retry_failures or all(
                                r["status"] == "ok" for r in payload["results"]
                            ):
                                continue
                        if (directory / "request.json").exists():
                            attempts = directory / "attempts"
                            attempts.mkdir(exist_ok=True)
                            archived = attempts / f"{len(list(attempts.iterdir())) + 1:04d}"
                            archived.mkdir()
                            for old in list(directory.iterdir()):
                                if old != attempts:
                                    shutil.move(str(old), archived / old.name)
                            _export(cells, output)
                        request = directory / "request.json"
                        _write_json(
                            request,
                            {
                                **options,
                                "method": method,
                                "label_ratio": ratio,
                                "dataset": dataset,
                                "index": index,
                            },
                        )
                        print(f"Running {method} {dataset} {ratio} index={index}", flush=True)
                        with (directory / "execution.log").open("w") as log:
                            result = subprocess.run(
                                [
                                    sys.executable,
                                    "-u",
                                    "-P",
                                    "-m",
                                    "nodeground.runtime.cell_worker",
                                    str(request),
                                ],
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                check=False,
                                env=worker_env,
                                **({"pass_fds": (lock_fd,)} if lock_fd is not None else {}),
                            )
                        if result.returncode or not destination.is_file():
                            _export(cells, output)
                            raise RunExecutionError(
                                f"Cell interrupted or setup failed. See {directory / 'execution.log'}"
                            )
                        completed += 1
                        # Double the checkpoint interval as the aggregate package grows.
                        if completed & (completed - 1) == 0:
                            _export(cells, output)
                            last_export = completed
        if last_export != completed:
            _export(cells, output)
        _print_run_summary(cells, output, len(methods) * multiplier)
        return output / "results.parquet"
