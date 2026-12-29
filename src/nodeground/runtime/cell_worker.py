"""One isolated model cell, with common measurements and result recording."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from nodeground.protocol import RATIOS

from .execution import _write_json, source_fingerprint
from .model_source import load_model_class, model_info, verify_model_source
from .serialization import flatten_summary, flatten_failure
from .types import RunMeasurements



def apply_settings_overrides(method, *, options, search_overrides):
    from nodeground.data.spec import DATA_OPTION_KEYS
    from .preflight import validate_search_overrides

    args = method.args
    method.settings.validate_options(
        options, method_name=args.method, additional_keys=DATA_OPTION_KEYS
    )
    args.hp_search_space = validate_search_overrides(getattr(args, "hp_search_space", ()), search_overrides)


def evaluate(options, directory):
    import torch

    from nodeground.models.registry import build_method_from_args, get_method_spec

    from .runner import run_node_classification_benchmark
    from .seeding import ExperimentIndex, set_seed

    if source_fingerprint() != options["source"]:
        raise RuntimeError("Execution code changed since the request was prepared")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    info = model_info(options)
    custom = info["source"] == "user"
    device = torch.device(options["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    exp = ExperimentIndex(options["index"])
    seed = exp.global_seed(dataset_name=options["dataset"])
    ratio = RATIOS[options["label_ratio"]]
    settings = {
        **options["config"].get("common", {}),
        **options["config"].get("methods", {}).get(options["method"], {}),
    }
    args = SimpleNamespace(
        **settings,
        method=options["method"],
        dataset=options["dataset"],
        device=device,
        index=options["index"],
        experiment_index=exp,
        seed=seed,
        train_seed=exp.train_seed(dataset_name=options["dataset"], resolved_split_index=options["index"]),
        hp_search_seed=exp.hp_search_seed(dataset_name=options["dataset"], resolved_split_index=options["index"]),
        train_ratio=ratio[0],
        val_ratio=ratio[1],
        test_ratio=ratio[2],
        results_dir=str(directory),
        require_fixed_split=True,
        hp_search_budget=options["search_budget"],
    )
    model_factory = None
    set_seed(seed)
    if custom:
        verify_model_source(options)
        args.model_entrypoint = options["wrapper"]
        args.label_ratio = options["label_ratio"]
        model_cls = load_model_class(
            options["wrapper"], expected_sha256=options["wrapper_sha256"]
        )
        from .preflight import resolve_model_config
        from .model_source import model_import_context

        settings = resolve_model_config(args.method, model_cls, settings)
        vars(args).update(settings)
        model_settings = getattr(model_cls, "settings", None)
        if model_settings is not None:
            with model_import_context(model_cls):
                model_settings.apply(args)
            apply_settings_overrides(
                SimpleNamespace(args=args, settings=model_settings), options=settings,
                search_overrides=options["config"].get("search_spaces", {}).get(args.method, {}),
            )
        elif options["config"].get("search_spaces", {}).get(args.method):
            raise ValueError("Shared search overrides require model settings")

        def model_factory():
            return model_cls(**settings)

        method = None
        spec = None
    else:
        method = build_method_from_args(args)
        spec = get_method_spec(options["method"])
        apply_settings_overrides(
            method, options=settings,
            search_overrides=options["config"].get("search_spaces", {}).get(args.method, {}),
        )
    from .preparation import prepare_cell_assets

    prepare_cell_assets(args, custom=custom)
    set_seed(seed)
    metadata = {
        "seed": seed, "device_type": device.type,
        "search_names": None if custom else {dimension.name for dimension in args.hp_search_space},
    }
    measurements = RunMeasurements()
    # Infrastructure errors abort without creating a scored result. An interrupted
    # cell is retried on resume; completed cells are never replaced implicitly.
    try:
        run_node_classification_benchmark(
            args, method=method, model_factory=model_factory, model_config=settings, identity=info,
            model_spec=spec, measurements=measurements,
        )
    except Exception as error:
        is_oom = isinstance(error, (torch.OutOfMemoryError, MemoryError))
        if not is_oom:
            if not custom or isinstance(error, (ImportError, OSError)):
                raise
            if not measurements.usercode_started:
                raise
        status = "oom" if is_oom else "runtime_failure"
        candidate = directory / "fit-summary.json"
        fit_summary = json.loads(candidate.read_text()) if candidate.exists() else None
        journal = directory / "trial-observations.json"
        trial_records = json.loads(journal.read_text()) if fit_summary is None and journal.exists() else None
        payload = flatten_failure(
            options, metadata=metadata, status=status,
            failure_reason=str(error) if is_oom else f"{type(error).__name__}: {error}",
            measurements=measurements, fit_summary=fit_summary, trial_records=trial_records,
        )
        _write_json(
            directory / "failure.json",
            {
                "status": status,
                "reason": str(error),
                "phase": "selected_prediction" if candidate.exists() else "fit",
            },
        )
        if source_fingerprint() != options["source"]:
            raise RuntimeError("Execution code changed during the failed cell")
        if custom:
            verify_model_source(options)
        _write_json(directory / "cell.json", payload, checksum=True)
        return payload
    summary = json.loads((directory / "results.json").read_text())
    if custom:
        verify_model_source(options)
    if source_fingerprint() != options["source"]:
        raise RuntimeError("Execution code changed during the cell")
    payload = flatten_summary(summary, options, metadata=metadata)
    _write_json(directory / "cell.json", payload, checksum=True)
    return payload


if __name__ == "__main__":
    request = Path(sys.argv[1])
    options = json.loads(request.read_text())
    evaluate(options, request.parent)
