"""Export comparison tables and selected figures from saved observations."""
import json
from types import SimpleNamespace

from .analysis import dataset_winrates, leaderboard, predictive_rows
from .paths import REFERENCE_ROOT
from .protocol import RATIOS, analysis_policy, protocol
from .integrity import (
    analysis_environment,
    dataframe_sha256,
    output_records,
    sha256,
    validate_output_directory,
    verify_reference,
    write_artifact_manifest,
)
from .resources import resource_tables
from .reporting import DEFAULT_FIGURES, REPORT_FIGURES, catalog
from .results import prepare_results

WORKFLOW_NOTE = "Benchmark workflow cost includes search and final prediction; frozen reference32 overhead."
LOCAL_COST_NOTE = "Costs depend on the hardware used for each run."


def _render_options(figures, formats, radar_models):
    figures = tuple(dict.fromkeys(figures))
    radar_models = tuple(dict.fromkeys(radar_models))
    if not figures or not set(figures) <= {*REPORT_FIGURES, "all"}:
        raise ValueError("Select known report figures or all")
    if "all" in figures:
        figures = REPORT_FIGURES
    if radar_models and "subgroup-rank-radar" not in figures:
        figures += ("subgroup-rank-radar",)
    formats = tuple(dict.fromkeys(formats))
    if not formats or not set(formats) <= {"png", "pdf"}:
        raise ValueError("Figure formats must contain pdf, png, or both")
    if "subgroup-rank-radar" in figures and not radar_models:
        raise ValueError("The subgroup radar requires --radar-models with method IDs, e.g. gcn2 graphpfn")

    return figures, formats, radar_models


def _baseline_provenance(baseline, baseline_manifest, benchmark_protocol):
    if baseline is None:
        baseline_source = baseline_manifest["source"]
        baseline_sha256 = baseline_manifest["sha256"]
        baseline_source_sha256 = baseline_manifest["source_sha256"]
        baseline_interpretation = benchmark_protocol["result_interpretation"]
    else:
        artifact = baseline.attrs.get("input_artifact")
        values_sha256 = dataframe_sha256(baseline)
        baseline_source = {"kind": "result_package" if artifact else "in_memory",
                           "artifact": artifact,
                           "cache": baseline.attrs.get("cache_source"),
                           "values_sha256": values_sha256}
        baseline_sha256 = (artifact["files"]["results.parquet"]["sha256"] if artifact
                           else values_sha256)
        baseline_source_sha256 = baseline_sha256
        baseline_interpretation = {
            "analysis_authority": "Final observations in the selected baseline package.",
            "score_source": "Final result metrics; trial metrics remain separate observations.",
            "resource_source": "Stored phase times and allocated CUDA memory observations.",
            "workflow_time": "fit_seconds + prediction_seconds, validated per run before aggregation.",
            "workflow_memory": "Maximum of applicable stored phase peaks per run before aggregation.",
            "reproduction_scope": "Report generation reaggregates the selected saved model observations.",
            "memory_zero_policy": benchmark_protocol["result_interpretation"]["memory_zero_policy"],
        }
    return (baseline_source, baseline_sha256, baseline_source_sha256,
            baseline_interpretation)


def _register_models(results, radar_models):
    for row in results[["method", "display_name", "family"]].drop_duplicates().itertuples():
        catalog.register(row.method, row.display_name, row.family)
    selector_rows = results[["model_selector", "method"]].drop_duplicates()
    if selector_rows.groupby("model_selector").method.nunique().gt(1).any():
        raise ValueError("Model selectors must identify one baseline or experiment model")
    selector_ids = dict(zip(selector_rows.model_selector, selector_rows.method))
    missing = set(radar_models) - set(selector_ids)
    if missing:
        raise ValueError(f"Unknown radar model selectors: {sorted(missing)}. "
                         f"Available: {sorted(selector_ids)}. Use method@experiment for local models.")
    selected_radar_ids = tuple(selector_ids[selector] for selector in radar_models)
    return selector_ids, selected_radar_ids


def _render_figures(results, board, *, output, figures, formats, details,
                    selected_radar_ids, indices, local_ids, comparison_note):
    import pandas as pd
    from .reporting import (
        pareto,
        elo,
        metric_ranks,
        style,
        subgroup_rank_matrix,
        subgroup_rank_radar,
        winrate_matrix,
    )
    from .reporting.style import ELO_STYLE, PARETO_STYLE, method_label_color

    needs_plot_rows = bool(set(figures) & {
        "metric-ranks-binary", "metric-ranks-multiclass",
        "subgroup-rank-matrix", "subgroup-rank-radar",
    })
    predictive = (predictive_rows(results)
                  if needs_plot_rows or "pairwise-winrate" in figures else None)
    methods = (tuple((r.display_name, r.family, r.method)
                     for r in predictive[["display_name", "family", "method"]]
                     .drop_duplicates().itertuples()) if predictive is not None else ())
    names = dict(zip(results.method, results.display_name))
    selected_radar_names = tuple(names[method] for method in selected_radar_ids)
    # Shorten local plot labels; keep original names in tables and baseline figures.
    from textwrap import wrap
    pareto_names = {key: "\n".join(wrap(value, width=18)) if key in local_ids else value
                    for key, value in names.items()}
    pareto_scale = max(2.0, 1.0 + len(local_ids) / 6) if local_ids else 1.0
    families = dict(zip(results.method, results.family))
    datasets = tuple(sorted(results.dataset.unique()))
    subgroup_scopes = {}
    if set(figures) & {"subgroup-rank-matrix", "subgroup-rank-radar"}:
        from .dataset_metadata import load_dataset_assignments
        columns = subgroup_rank_matrix._matrix_columns(
            datasets, load_dataset_assignments(datasets), minimum_group_size=2)
        subgroup_scopes = {
            "subgroup-rank-matrix": {dataset for column in columns for dataset in column.datasets},
            "subgroup-rank-radar": {
                dataset for column in columns if column.dimension_key != "feature_alignment"
                for dataset in column.datasets},
        }
    subgroup_omissions = {
        name: "No displayed subgroup contains at least two selected datasets"
        for name in ("subgroup-rank-matrix", "subgroup-rank-radar")
        if name in figures and not subgroup_scopes[name]
    }
    paths = []
    figure_inputs = {}
    omitted_figures = {}

    def record_figure(generated, source):
        paths.extend(generated)
        for path in generated:
            if path.suffix in {".png", ".pdf"}:
                figure_inputs[str(path.relative_to(output))] = source

    def predictive_markers(frame, *, task_type=None, datasets=None):
        if task_type is not None:
            frame = frame[frame.task_type.eq(task_type)]
        if datasets is not None:
            frame = frame[frame.dataset.isin(datasets)]
        return style.imputed_methods(frame.loc[frame.performance_imputed, "display_name"])

    for ratio, frame in board.groupby("label_ratio", sort=True):
        print(f"Rendering {ratio}…", flush=True)
        with style.imputed_methods(frame.loc[frame.performance_imputed_pct.gt(0), "display_name"]):
            directory = output / ratio
            directory.mkdir(exist_ok=True)
            predictive_frame = predictive[predictive.label_ratio.eq(ratio)] if predictive is not None else None
            plot_rows = (
                [dict(row, split=ratio.replace("-", "/"), method=row["display_name"])
                 for row in predictive_frame.to_dict("records")]
                if needs_plot_rows else None
            )
            if "elo" in figures:
                points = [SimpleNamespace(**dict(row, imputed_pct=row["performance_imputed_pct"]))
                          for row in frame.to_dict("records")]
                elo_style = dict(ELO_STYLE)
                elo_style.update(figure_width=max(elo_style["figure_width"], .42 * len(names)),
                                 figure_height=3.4, method_label_rotation=90.0,
                                 method_label_fontsize=8.0)
                if local_ids:
                    elo_style.update(
                        figure_width=max(elo_style["figure_width"], 0.35 * len(names)),
                        figure_height=max(elo_style["figure_height"],
                                          2.0 + 0.065 * max(map(len, names.values()))),
                        method_label_rotation=65.0,
                    )
                record_figure(elo.render(points, "elo", output_dir=directory, display_names=names,
                    comparison_note="S: successful runs (%); R: GCN score replacements (%). Unmarked: S100 / R0.\n"
                                    "D/T: Default/Tuned. Full per-configuration coverage: leaderboard.csv.",
                    formats=formats, method_label_colors={m: method_label_color(m) for m in names},
                    **elo_style), "leaderboard.csv")
            for task in ("binary", "multiclass"):
                if f"metric-ranks-{task}" not in figures:
                    continue
                if not results.loc[results.label_ratio.eq(ratio), "task_type"].eq(task).any():
                    omitted_figures[f"{ratio}/metric-ranks-{task}"] = "No datasets of this task type in the selected scope"
                    continue
                with predictive_markers(predictive_frame, task_type=task):
                    record_figure(metric_ranks.generate(task_type=task, output_stem=f"metric-ranks-{task}",
                        rows=plot_rows, input_path=None, methods=tuple(m[0] for m in methods), cohort_datasets=datasets,
                        split_name=ratio.replace("-", "/"), indices=indices, output_dir=directory, formats=formats,
                        method_label_colors={m[0]: method_label_color(m[0]) for m in methods},
                        figure_width=12.0 if local_ids else 7.2,
                        figure_height=max(3.528, 1.2 + 0.18 * len(methods)) if local_ids else 3.528,
                        fit_method_labels=bool(local_ids)), "results.csv (predictive configurations)")
            for name in ("subgroup-rank-matrix", "subgroup-rank-radar"):
                if name not in figures:
                    continue
                if name in subgroup_omissions:
                    omitted_figures[f"{ratio}/{name}"] = subgroup_omissions[name]
                    continue
                with predictive_markers(predictive_frame, datasets=subgroup_scopes[name]):
                    if name == "subgroup-rank-matrix":
                        generated = subgroup_rank_matrix.render(ratio.replace("-", "/"),
                            datasets, name, methods, None, rows=plot_rows, indices=indices,
                            output_dir=directory, formats=formats)
                    else:
                        generated = subgroup_rank_radar.render(split_name=ratio.replace("-", "/"),
                            datasets=datasets, methods=methods, input_path=None, rows=plot_rows, output_dir=directory,
                            selected_methods=selected_radar_names, indices=indices, formats=formats, export_data=details)
                record_figure(generated, "results.csv (predictive configurations) + fixed descriptors")
            if "workflow-pareto" in figures:
                eligible = frame[frame.pareto_eligible]
                pareto_rows = [dict(row, resource="workflow_seconds")
                               for row in eligible.to_dict("records")]
                if eligible.empty:
                    omitted_figures[f"{ratio}/workflow-pareto"] = (
                        "No configurations have complete effective coverage and defined fixed-pool workflow overhead; "
                        "see pareto-exclusions.csv for per-configuration reasons.")
                else:
                    note = ("Workflow: search + final prediction.\n"
                            "Effective costs / frozen reference32.\n"
                            f"Included {len(eligible)}/{len(frame)}; coverage: leaderboard.csv.\n"
                            "GCN replacements marked; rates: leaderboard.csv.")
                    if comparison_note:
                        note += "\n" + comparison_note
                    record_figure(pareto.render_pareto("workflow_seconds", ratio,
                        "workflow-pareto", rows=pareto_rows, formats=formats, expected_count=len(eligible), output_dir=directory,
                        label_config_ids=set(eligible.loc[eligible.source.isin(["user", "native"]), "config_id"]),
                        display_names=pareto_names, method_families=families, integrated_family_style=True,
                        comparison_note=note,
                        legend_single_column=True, **{**PARETO_STYLE,
                            "figure_width": 2.975 * pareto_scale, "figure_height": 2.89 * pareto_scale}), "leaderboard.csv")
            if "pairwise-winrate" in figures:
                winrates = dataset_winrates(predictive_frame)
                if details:
                    winrates_path = directory / "pairwise-winrate.csv"
                    pd.DataFrame(winrates).to_csv(winrates_path, index=False)
                    paths.append(winrates_path)
                with predictive_markers(predictive_frame):
                    record_figure(winrate_matrix.render_winrate_matrix(winrates,
                    directory / "pairwise-winrate.png", directory / "pairwise-winrate.pdf",
                    formats=formats, fit_method_labels=bool(local_ids)), "results.csv (predictive configurations)")
    return paths, figure_inputs, omitted_figures


@catalog.method_context()
def generate_report(user=None, *, output, baseline=None, mode=None, prepared=None,
                    datasets=None, ratios=None, figures=DEFAULT_FIGURES,
                    formats=("pdf",), details=False, radar_models=()):
    output = validate_output_directory(output, kind="report")
    import matplotlib
    matplotlib.use("Agg")
    figures, formats, radar_models = _render_options(figures, formats, radar_models)

    previous_manifest = output / "report.json"
    previous = json.loads(previous_manifest.read_text()) if previous_manifest.is_file() else {}
    previous_artifacts = (previous.get("artifacts", {})
                          if previous.get("schema_version") == "nodeground.report.v1" else {})
    environment = analysis_environment()
    baseline_manifest = verify_reference()
    input_names = [name for name in baseline_manifest["files"]
                   if baseline is None or name != "results.parquet"]
    input_state = output_records(REFERENCE_ROOT, [REFERENCE_ROOT / name for name in input_names])
    benchmark_protocol = protocol()
    policy = analysis_policy()
    results = prepare_results(user, baseline=baseline, mode=mode, datasets=datasets,
                              ratios=ratios) if prepared is None else prepared[0]
    if results.attrs.get("analysis_protocol") != policy["id"]:
        raise ValueError("Prepared results do not match the current analysis protocol")
    if mode is None:
        if prepared is None:
            mode = results.attrs["evaluation_scope"]["mode"]
        else:
            modes = set(prepared[1]["mode"])
            mode = next(iter(modes)) if len(modes) == 1 else None
    if mode not in {"lite", "full"}:
        raise ValueError("Prepared results must have one Lite or Full report mode")
    (baseline_source, baseline_sha256, baseline_source_sha256,
     baseline_interpretation) = _baseline_provenance(baseline, baseline_manifest, benchmark_protocol)
    selector_ids, selected_radar_ids = _register_models(results, radar_models)
    selected_scope = results.attrs.get("evaluation_scope", {})
    selected_datasets = sorted(results.dataset.unique())
    dataset_label = ", ".join(selected_datasets) if len(selected_datasets) <= 5 else f"{len(selected_datasets)} datasets"
    print(f"Report scope: {mode.title()}, {dataset_label}, "
          f"ratios={sorted(results.label_ratio.unique())}, "
          f"indices={sorted(int(index) for index in results['index'].unique())}", flush=True)
    print(f"Models: {', '.join(sorted(selector_ids))}", flush=True)
    local_ids = set(results.loc[results.source.isin(["user", "native"]), "method"])
    comparison_note = LOCAL_COST_NOTE if local_ids else None
    if comparison_note:
        print("Time comparison: " + comparison_note.replace("\n", " "), flush=True)
    if radar_models:
        print(f"Radar models: {', '.join(radar_models)}", flush=True)
    print("Aggregating results and dataset-bootstrap intervals…", flush=True)
    cells, resource_summary = resource_tables(results, mode=mode)
    board = (leaderboard(results, resource_summary=resource_summary)
             if prepared is None else prepared[1])
    indices = tuple(benchmark_protocol["aggregation"]["indices_by_mode"][mode])
    if set(results["index"]) != set(indices) or not set(board["mode"]) == {mode}:
        raise ValueError("Prepared results/leaderboard do not match requested report mode")
    datasets = tuple(sorted(results.dataset.unique()))
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "results.csv", index=False)
    board.to_csv(output / "leaderboard.csv", index=False)
    resource_summary.to_csv(output / "resource-summary.csv", index=False)
    paths = [output / name for name in ("results.csv", "leaderboard.csv", "resource-summary.csv")]
    exclusions = board.loc[~board.pareto_eligible, ["label_ratio", "config_id", "display_name",
        "success_pct", "performance_imputed_pct", "cost_imputed_pct", "workflow_cost_valid_datasets", "pareto_exclusion_reason"]]
    if "workflow-pareto" in figures:
        exclusions.to_csv(output / "pareto-exclusions.csv", index=False)
        paths.append(output / "pareto-exclusions.csv")
    if details:
        cells.to_csv(output / "resource-cells.csv", index=False)
        paths.append(output / "resource-cells.csv")
    generated, figure_inputs, omitted_figures = _render_figures(
        results, board, output=output, figures=figures, formats=formats, details=details,
        selected_radar_ids=selected_radar_ids, indices=indices, local_ids=local_ids,
        comparison_note=comparison_note,
    )
    paths.extend(generated)
    from . import statistics
    from .paths import PACKAGE_ROOT
    if analysis_environment()["code_sha256"] != environment["code_sha256"]:
        raise ValueError("Analysis code changed during report generation")
    inputs = output_records(REFERENCE_ROOT, [REFERENCE_ROOT / name for name in input_names])
    if input_state != inputs:
        raise ValueError("Analysis inputs changed during report generation")
    for name, record in inputs.items():
        record["role"] = baseline_manifest["files"][name]["role"]
    inputs["manifest.json"] = output_records(REFERENCE_ROOT, [REFERENCE_ROOT / "manifest.json"])["manifest.json"]
    environment["render_assets"] = output_records(PACKAGE_ROOT, PACKAGE_ROOT.rglob("*.ttf"))
    metadata = {"schema_version": "nodeground.report.v1", "mode": mode,
        "analysis_protocol": policy["id"], "analysis_policy": policy,
        "resource_reference_pool_id": policy["resource_reference_pool_id"],
        "evaluation_scope": {"datasets": datasets, "ratios": sorted(results.label_ratio.unique()),
                             "inferred": selected_scope.get("inferred", []),
                             "complete_benchmark": set(datasets) == set(benchmark_protocol["datasets"])
                             and set(results.label_ratio) == set(RATIOS)},
        "inputs": inputs, "baseline_source": baseline_source,
        "fixed_descriptor_source": baseline_manifest["fixed_descriptor_source"],
        "analysis_environment": environment,
        "aggregation": {"scope": "fresh aggregation" if prepared is None else "rendering of supplied aggregation; not a fresh aggregation verification",
                        "rules": policy["aggregation"],
                        "prepared_results_sha256": dataframe_sha256(results),
                        "leaderboard_values_sha256": dataframe_sha256(board),
                        "elo_bootstrap_seed": statistics._ELO_BOOTSTRAP_SEED,
                        "improvability_bootstrap_seed": statistics._IMPROVABILITY_BOOTSTRAP_SEED},
        "user_input": None if user is None else {"values_sha256": dataframe_sha256(user),
                                                "artifact": user.attrs.get("input_artifact")},
        "figure_inputs": figure_inputs,
        "render_settings": {"figures": list(figures), "formats": list(formats),
                            "details": bool(details), "radar_models": list(radar_models)},
        "omitted_figures": omitted_figures,
        "pareto_exclusions": exclusions.to_dict("records") if "workflow-pareto" in figures else [],
        "baseline_sha256": baseline_sha256, "elo_bootstrap_rounds": statistics._ELO_BOOTSTRAP_ROUNDS,
        "baseline_source_sha256": baseline_source_sha256,
        "baseline_interpretation": baseline_interpretation,
        "improvability_bootstrap_rounds": statistics._IMPROVABILITY_BOOTSTRAP_ROUNDS,
        "indices": indices, "overhead_reference": benchmark_protocol["reference_configuration_ids"],
        "timing_note": WORKFLOW_NOTE + " Costs are not normalized across hardware.",
        "imputation_note": policy["performance"] + " " + policy["costs"],
        "memory_note": policy["workflow_memory"] + " Original measurement statuses and raw zeros remain preserved.",
        "rank_note": "Leaderboard ranks precede repeat averaging; metric/subgroup plots rank repeat means. Subgroup matrix uses accuracy; radar uses primary metric."}
    files = sorted(str(path.relative_to(output)) for path in paths)
    metadata["files"] = files
    for name, record in previous_artifacts.items():
        stale = output / name
        if (name not in files and stale.is_file()
                and stale.resolve().is_relative_to(output.resolve())
                and sha256(stale) == record.get("sha256")):
            stale.unlink()
    write_artifact_manifest(output, "report.json", metadata, paths)
    print(f"Report summary ({len(results)} prepared result rows): "
          f"failures={int(results.status.ne('ok').sum())}, "
          f"performance replacements={int(results.performance_imputed.sum())}, "
          f"Pareto eligible={int(board.pareto_eligible.sum())}/{len(board)}.", flush=True)
    print(f"Actual scope: {mode.title()}, {dataset_label}, "
          f"ratios={sorted(results.label_ratio.unique())}, "
          f"indices={sorted(int(index) for index in results['index'].unique())}", flush=True)
    return board
