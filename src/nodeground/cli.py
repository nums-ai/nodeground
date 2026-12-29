"""Small public command surface."""
import argparse

DEFAULT_HF_REVISION = "v1"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nodeground")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="Compare results; export tables and figures for the selected scope")
    report.add_argument("--results", nargs="+", help="Result package directories or their results.parquet files")
    baseline = report.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-package", help="Verified local baseline package containing the 32 fixed overhead references")
    baseline.add_argument("--baseline-hf", help="HF dataset repository containing the baseline package")
    report.add_argument("--revision", help=f"HF tag or commit (default: {DEFAULT_HF_REVISION})")
    report.add_argument("--path", help="Package path in the HF repository (default: experiment_results/v1)")
    report.add_argument("--cache-dir", help="Writable result-cache directory")
    report.add_argument("--offline", action="store_true", default=None, help="Use only a previously verified HF cache")
    report.add_argument("--expected-request", help="JSON request that must match the cached experiment")
    report.add_argument("--output", required=True)
    report.add_argument("--mode", choices=("lite", "full"), help="Infer from complete local packages; full for the bundled baseline")
    report.add_argument("--datasets", nargs="+", help="Dataset subset; infer common local scope, or use all datasets for the bundled baseline")
    report.add_argument("--ratios", nargs="+", choices=("10-10-80", "50-25-25"))
    from .reporting import DEFAULT_FIGURES, REPORT_FIGURES
    report.add_argument("--figures", nargs="+", choices=(*REPORT_FIGURES, "all"),
                        default=DEFAULT_FIGURES, help="Figures to export (default: elo workflow-pareto)")
    report.add_argument("--format", choices=("pdf", "png", "both"), default="pdf",
                        help="Figure format (default: pdf)")
    report.add_argument("--details", action="store_true",
                        help="Export dataset-level resources and numeric tables for requested pairwise/radar figures")
    report.add_argument("--radar-models", nargs="+", default=(),
                        help="Model selectors: method for baseline, method@experiment for a local run; also adds the radar figure")
    audit = commands.add_parser("audit", help="Verify frozen HF observations and compare selected trials")
    audit.add_argument("--hf-results-root", required=True, help="Directory with results.parquet and trials.parquet")
    audit.add_argument("--output", required=True)
    verify = commands.add_parser("verify", help="Verify report, audit or experiment output integrity")
    verify.add_argument("--manifest", required=True, help="Package manifest.json, report.json, audit.json or experiment.json")
    run = commands.add_parser("run", help="Train/adapt built-in or custom models and save results and trials")
    model = run.add_mutually_exclusive_group(required=True)
    model.add_argument("--methods", nargs="+", help="Built-in model IDs from nodeground methods")
    model.add_argument("--wrapper", help="/path/to/model.py:ModelClass")
    run.add_argument("--method", help="Unique machine-readable ID for a custom model")
    run.add_argument("--name", help="Display name for a custom model")
    run.add_argument("--family", choices=("foundation", "supervised"),
                     help="Custom model family (defaults to the class method_family declaration)")
    run.add_argument("--variant", choices=("default", "hp_tuned", "canonical"),
                     help="Result variant for a model managing its own search; settings-based variants follow family and budget")
    run.add_argument("--experiment", required=True, help="ID for this execution, separate from the model ID")
    run.add_argument("--output", required=True)
    run.add_argument("--datasets", nargs="+", help="All 51 datasets by default")
    run.add_argument("--ratios", nargs="+", choices=("10-10-80", "50-25-25"))
    run.add_argument("--mode", choices=("lite", "full"), default="lite")
    run.add_argument("--device", default="cpu")
    run.add_argument("--search-budget", type=int, default=1,
                     help="Total candidate budget including the default (1 means default only)")
    run.add_argument("--config", help="JSON containing common, methods and search_spaces settings")
    run.add_argument("--retry-failures", action="store_true")
    run.add_argument("--report", action="store_true",
                     help="After verifying the complete package, compare it with the baseline under OUTPUT/report")
    prepare = commands.add_parser("prepare", help="Download data, fixed partitions and optional model assets without training")
    prepare.add_argument("--datasets", nargs="+", help="All 51 datasets by default")
    for command in (run, prepare):
        command.add_argument("--exclude-datasets", nargs="+", metavar="ID",
                             help="Omit dataset IDs from the selected scope, e.g. deezer")
    prepare.add_argument("--methods", nargs="+", help="Also prepare these built-in model assets")
    prepare.add_argument("--config", help="Run configuration JSON used to resolve model asset paths")
    prepare.add_argument("--device", default="cpu", help="Match the run device for external model configuration; no CUDA execution")
    methods = commands.add_parser("methods", help="List built-in models, or inspect defaults/search space")
    methods.add_argument("--method", help="Inspect settings for this model")
    methods.add_argument("--output", help="Export this model's defaults and search space as a runnable JSON configuration")
    check = commands.add_parser("check", help="Inspect imports, settings and local checkpoints without downloading")
    check.add_argument("--method", required=True)
    check.add_argument("--config", help="Run configuration JSON used to check this model's settings and paths")
    check.add_argument("--skip-import-check", action="store_true", help="Skip Python import probes")
    cache = commands.add_parser("cache", help="Download or explicitly publish completed result packages")
    cache_commands = cache.add_subparsers(dest="cache_command", required=True)
    fetch = cache_commands.add_parser("fetch", help="Verify and download a package; print its local directory")
    fetch.add_argument("--repo", required=True)
    fetch.add_argument("--revision", default=DEFAULT_HF_REVISION, help="HF tag or commit (default: %(default)s)")
    fetch.add_argument("--path", default="experiment_results/v1")
    fetch.add_argument("--cache-dir")
    fetch.add_argument("--offline", action="store_true")
    fetch.add_argument("--expected-request", help="JSON request that must exactly match")
    publish = cache_commands.add_parser("publish", help="Validate and publish the exact three package files")
    publish.add_argument("--package", required=True)
    publish.add_argument("--repo", required=True)
    publish.add_argument("--path", required=True)
    publish.add_argument("--revision", default="main")
    publish.add_argument("--message", default="Publish NodeGround result package")
    publish.add_argument("--parent-commit", help="Expected parent SHA; reject concurrent repository changes")
    args = parser.parse_args(argv)
    if args.command in ("run", "prepare") and args.exclude_datasets:
        from .protocol import protocol

        selected = args.datasets or protocol()["datasets"]
        excluded = set(args.exclude_datasets)
        if not excluded <= set(selected) & set(protocol()["datasets"]):
            parser.error("--exclude-datasets must name datasets in the selected scope")
        args.datasets = [name for name in selected if name not in excluded]
        if not args.datasets:
            parser.error("--exclude-datasets leaves no datasets to run")
    if args.command == "methods" and args.output and not args.method:
        parser.error("methods --output requires --method")
    if args.command == "report":
        hf_options = ("revision", "path", "cache_dir", "offline", "expected_request")
        explicit = ["--" + key.replace("_", "-") for key in hf_options if getattr(args, key) is not None]
        if explicit and not args.baseline_hf:
            parser.error(f"{', '.join(explicit)} require --baseline-hf")
    if args.command == "run":
        if args.wrapper:
            if not args.method or not args.name:
                parser.error("run --wrapper requires --method and --name")
        elif any(getattr(args, option) is not None for option in ("method", "name", "family", "variant")):
            parser.error("--method, --name, --family and --variant require --wrapper")
    from .cache import ResultCacheError
    from .runtime.execution import RunExecutionError
    try:
        _execute(args)
    except (ValueError, OSError, ResultCacheError, RunExecutionError) as error:
        parser.exit(2, f"nodeground: {error}\n")


def _read_json(path):
    import json
    from pathlib import Path
    return json.loads(Path(path).read_text()) if path else None


def _execute(args):
    if args.command == "report":
        from .report import generate_report
        from .results import package_input, read_experiments, read_results
        baseline = read_results(args.baseline_package) if args.baseline_package else None
        if args.baseline_hf:
            from .cache import fetch_package
            package = fetch_package(args.baseline_hf, revision=args.revision if args.revision is not None else DEFAULT_HF_REVISION,
                                    path=args.path if args.path is not None else "experiment_results/v1",
                                    cache_dir=args.cache_dir, offline=bool(args.offline),
                                    expected_request=_read_json(args.expected_request))
            baseline = package.results.copy()
            baseline.attrs["input_artifact"] = package_input(package)
            baseline.attrs["cache_source"] = package.cache_source
        user = read_experiments(args.results or [])
        return generate_report(user, baseline=baseline, output=args.output, mode=args.mode,
                               datasets=args.datasets, ratios=args.ratios, figures=args.figures,
                               formats=("png", "pdf") if args.format == "both" else (args.format,),
                               details=args.details, radar_models=args.radar_models)
    elif args.command == "audit":
        from .audit import audit_results
        metadata = audit_results(hf_results_root=args.hf_results_root, output=args.output)
        print(metadata["counts"])
    elif args.command == "verify":
        from pathlib import Path

        from .package import load_package
        from .integrity import verify_artifacts
        if Path(args.manifest).name == "manifest.json":
            package = load_package(Path(args.manifest).parent)
            print({"schema_version": package.manifest["schema_version"],
                   "status": package.manifest["status"], "rows": len(package.results),
                   "trials": len(package.trials)})
        else:
            print(verify_artifacts(args.manifest))
    elif args.command == "run":
        from .runtime.execution import run
        result = run(methods=args.methods, wrapper=args.wrapper, method=args.method, name=args.name,
                  family=args.family, variant=args.variant, output=args.output, experiment=args.experiment,
                  mode=args.mode, datasets=args.datasets, ratios=args.ratios, device=args.device,
                  search_budget=args.search_budget, retry_failures=args.retry_failures,
                  config=_read_json(args.config))
        if args.report:
            from pathlib import Path
            from shlex import quote

            from .report import generate_report
            from .results import read_experiments

            directory = Path(result).parent
            report_directory = directory / "report"
            try:
                generate_report(read_experiments([result], require_complete=True), output=report_directory)
            except Exception as error:
                from .runtime.execution import RunExecutionError

                raise RunExecutionError(
                    f"Run output retained at {directory}; report generation failed: {error}. "
                    f"Retry in a new or empty directory, for example: nodeground report "
                    f"--results {quote(str(directory))} "
                    f"--output {quote(str(directory / 'report-retry'))}"
                ) from error
            print(f"Report: {report_directory}")
        return result
    elif args.command == "prepare":
        from .runtime.preparation import prepare

        prepare(datasets=args.datasets, methods=args.methods, config=_read_json(args.config),
                device=args.device)
    elif args.command == "methods":
        import json

        from .runtime.execution import list_methods
        settings = list_methods(args.method)
        if args.output:
            from pathlib import Path

            method = settings["method"]
            config = {
                "methods": {method: settings["defaults"]},
                "search_spaces": {
                    method: {dimension["name"]: {
                        key: value for key, value in dimension.items() if key != "name"
                    } for dimension in settings["search_space"]}
                },
            }
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
            print(output)
        else:
            print(json.dumps(settings, indent=2))
    elif args.command == "check":
        import json

        from .runtime.checks import check_method
        result = check_method(args.method, config=_read_json(args.config),
                              run_import_check=not args.skip_import_check)
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)
    elif args.command == "cache":
        import json

        from .cache import fetch_package, publish_package
        if args.cache_command == "fetch":
            package = fetch_package(args.repo, revision=args.revision, path=args.path,
                                    cache_dir=args.cache_dir, offline=args.offline,
                                    expected_request=_read_json(args.expected_request))
            print(package.root)
        else:
            print(json.dumps(publish_package(args.package, repo_id=args.repo, path=args.path,
                                             revision=args.revision, message=args.message,
                                             parent_commit=args.parent_commit), indent=2))


if __name__ == "__main__":
    main()
