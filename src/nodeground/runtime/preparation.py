"""Prepare cached data and model assets before measured execution."""

from nodeground.models.registry import get_method_spec
from nodeground.protocol import protocol


def prepare_cell_assets(args, *, custom=False):
    from nodeground.data.load import prepare_dataset
    from nodeground.data.split_artifacts import ensure_benchmark_split_release

    print(f"[Prepare] Dataset and fixed partitions: {args.dataset}", flush=True)
    ensure_benchmark_split_release("v1", dataset=args.dataset)
    prepare_dataset(args.dataset)
    if not custom:
        from nodeground.models.foundation.assets import prepare_foundation_assets

        print(f"[Prepare] Model assets: {args.method}", flush=True)
        prepare_foundation_assets(args.method, args)
    args.local_files_only = True


def prepare(*, datasets=None, methods=None, config=None, device="cpu"):
    """Download selected assets without fitting a model or writing results."""
    from nodeground.data.load import prepare_dataset
    from nodeground.data.split_artifacts import ensure_benchmark_split_release
    from nodeground.models.foundation.assets import prepare_foundation_assets

    from .preflight import EXECUTION_SETTING_KEYS, validate_model_settings

    datasets = list(protocol()["datasets"] if datasets is None else datasets)
    if (not datasets or len(set(datasets)) != len(datasets)
            or not set(datasets) <= set(protocol()["datasets"])):
        raise ValueError("Unknown, empty or duplicate dataset selection")
    methods = [get_method_spec(method).canonical_name for method in (methods or ())]
    if len(set(methods)) != len(methods):
        raise ValueError("Select distinct methods")
    config = {} if config is None else config
    if (not isinstance(config, dict) or set(config) - {"common", "methods", "search_spaces"}
            or any(not isinstance(config.get(key, {}), dict)
                   for key in ("common", "methods", "search_spaces"))):
        raise ValueError("Config must contain common, methods and/or search_spaces dictionaries")
    if set(config.get("methods", {})) - set(methods) or set(config.get("search_spaces", {})) - set(methods):
        raise ValueError("Config method keys must match selected canonical IDs")
    for options in [config.get("common", {}), *config.get("methods", {}).values()]:
        if not isinstance(options, dict) or set(options) & EXECUTION_SETTING_KEYS:
            raise ValueError("Config cannot override the execution identity, split or search budget")
    arguments = {
        method: validate_model_settings(
            method, options={**config.get("common", {}), **config.get("methods", {}).get(method, {})},
            search_overrides=config.get("search_spaces", {}).get(method, {}),
            execution_args={"device": device, "dataset": datasets[0], "hp_search_budget": 1},
        ) for method in methods
    }
    try:
        if "deezer" in datasets:
            from nodeground.data.dataset_artifacts import open_deezer_file

            open_deezer_file().close()
        print("Preparing fixed partitions", flush=True)
        ensure_benchmark_split_release("v1")
        for dataset in datasets:
            print(f"Preparing dataset: {dataset}", flush=True)
            prepare_dataset(dataset)
        for method, args in arguments.items():
            print(f"Preparing model assets: {method}", flush=True)
            prepare_foundation_assets(method, args)
    except (RuntimeError, OSError) as error:
        from .execution import RunExecutionError

        raise RunExecutionError(f"Asset preparation failed: {error}") from error
    print("Asset preparation complete. No models were fitted.", flush=True)
