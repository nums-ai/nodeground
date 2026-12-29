"""Saved observations remain linked, verifiable and usable in public reports."""

import json

import pandas as pd
import pytest

from nodeground.package import load_package, write_package


def _request(indices=(0,)):
    return {
        "search_budgets": {"gcn": 1},
        "scope": {
            "methods": ["gcn"], "datasets": ["cora"], "ratios": ["50-25-25"],
            "indices": list(indices), "variants": {"gcn": ["hp_tuned"]},
        },
    }


def _result(**values):
    return {
        "method": "gcn", "display_name": "GCN", "family": "supervised",
        "dataset": "cora", "label_ratio": "50-25-25", "index": 0,
        "variant": "hp_tuned", "source": "native", "status": "ok",
        "task_type": "multiclass",
        "selection_metric": "ce_loss", "selection_mode": "min",
        "accuracy_test": 0.9, "fit_seconds": 1.0,
        "prediction_seconds": 2.0, "workflow_seconds": 3.0,
        "gpu_memory_applicable": True,
        **values,
    }


def test_package_roundtrip_preserves_observations_settings_and_trial_links(tmp_path):
    settings = {"gcn": {"fixed": {}, "search_space": [
        {"name": "hidden_dim", "kind": "choice", "values": [16, 32]},
    ]}}
    parameters = json.dumps({"hidden_dim": 16})
    final = _result(selected_trial_id=2, seed=42, hyperparameters_json=parameters,
                    cross_entropy_validation=0.5)
    failed = _result(index=1, status="oom", accuracy_test=None, fit_seconds=None,
                     prediction_seconds=None, workflow_seconds=None)
    candidate = {
        key: value for key, value in final.items()
        if key not in {"variant", "selected_trial_id", "fit_seconds",
                       "prediction_seconds", "workflow_seconds", "status", "failure_reason",
                       "gpu_memory_applicable"}
    }
    candidate.update(trial_id=2, selected=True, accuracy_test=0.7,
                     cross_entropy_validation=0.4)
    written = write_package(tmp_path, [final, failed], [candidate],
                            experiment_id="example", request=_request((0, 1)),
                            metadata={"method_settings": settings})
    loaded = load_package(tmp_path, require_complete=True,
                          expected_request=_request((0, 1)))

    pd.testing.assert_frame_equal(loaded.results, written.results)
    pd.testing.assert_frame_equal(loaded.trials, written.trials)
    observed, failure = loaded.results.iloc[0], loaded.results.iloc[1]
    selected = loaded.trials.iloc[0]
    assert observed.selected_trial_id == selected.trial_id == 2
    assert selected.selected and selected["index"] == observed["index"] == 0
    assert observed.accuracy_test == 0.9 and selected.accuracy_test == 0.7
    assert loaded.manifest["metadata"]["method_settings"] == settings
    assert json.loads(observed.hyperparameters_json) == {"hidden_dim": 16}
    assert observed.seed == selected.seed == 42
    assert observed.gpu_memory_applicable
    assert failure.status == "oom"
    assert failure[["accuracy_test", "fit_seconds", "prediction_seconds",
                    "workflow_seconds"]].isna().all()
    assert loaded.manifest["request"] == _request((0, 1))
    from nodeground.audit import selected_trial_comparison

    comparison = selected_trial_comparison(loaded.results, loaded.trials).iloc[0]
    assert comparison.hyperparameters_equal and comparison.candidate_rows == 1
    assert comparison.selection_validation_delta == pytest.approx(0.1)
    assert comparison.primary_test_delta == pytest.approx(0.2)
    with pytest.raises(ValueError, match="Unknown package columns"):
        write_package(tmp_path / "extra", [_result(extra_observation=0.25)], [],
                      experiment_id="example", request=_request())


def test_corrupted_package_is_rejected(tmp_path):
    write_package(tmp_path, [_result()], [], experiment_id="example", request=_request())
    with (tmp_path / "results.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum or size mismatch"):
        load_package(tmp_path)


def test_missing_selected_trial_is_rejected_before_writing(tmp_path):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Selected trial link"):
        write_package(output, [_result(selected_trial_id=2)], [],
                      experiment_id="example", request=_request())
    assert not output.exists()


def test_invalid_metadata_is_rejected_without_changing_any_package_files(tmp_path):
    existing = tmp_path / "existing"
    write_package(existing, [_result()], [], experiment_id="example", request=_request())
    recorded = {path.name: path.read_bytes() for path in existing.iterdir()}
    new = tmp_path / "new"
    for metadata in ({"value": float("nan")}, {"value": object()}):
        for output in (new, existing):
            with pytest.raises((ValueError, TypeError)):
                write_package(output, [_result(accuracy_test=0.5)], [],
                              experiment_id="example", request=_request(), metadata=metadata)
        assert not new.exists()
        assert {path.name: path.read_bytes() for path in existing.iterdir()} == recorded
        assert load_package(existing, require_complete=True).results.iloc[0].accuracy_test == 0.9


def test_partial_results_are_not_reported_as_a_complete_request(tmp_path):
    request = _request((0, 1))
    write_package(tmp_path, [_result()], [], experiment_id="example",
                  request=request, status="partial")
    assert len(load_package(tmp_path).results) == 1
    with pytest.raises(ValueError, match="partial"):
        load_package(tmp_path, require_complete=True)
    with pytest.raises(ValueError, match="missing requested"):
        write_package(tmp_path, [_result()], [], experiment_id="example", request=request)


def test_loading_with_different_request_is_rejected(tmp_path):
    write_package(tmp_path, [_result()], [], experiment_id="example", request=_request())
    altered = _request()
    altered["search_budgets"]["gcn"] = 2
    with pytest.raises(ValueError, match="expected configuration"):
        load_package(tmp_path, expected_request=altered)


@pytest.fixture
def report_packages(tmp_path):
    from nodeground.results import load_baseline, read_results

    rows = load_baseline()
    rows = rows[rows.dataset.isin(["cora", "texas"]) & rows["index"].eq(0)].copy()
    rows["experiment_id"] = "example"
    rows["selected_trial_id"] = None
    variants = {method: sorted(group.variant.unique()) for method, group in rows.groupby("method")}
    request = {"scope": {"methods": sorted(variants), "variants": variants,
                         "datasets": ["cora", "texas"], "ratios": ["10-10-80", "50-25-25"],
                         "indices": [0]}}
    write_package(tmp_path / "baseline", rows, [], experiment_id="example", request=request)
    write_package(tmp_path / "local", [_result(
        macro_f1_test=0.8, cross_entropy_test=0.2, gpu_memory_applicable=False,
    )], [], experiment_id="example", request=_request())
    return read_results(tmp_path / "baseline"), read_results(tmp_path / "local"), request


def test_report_infers_packaged_baseline_and_common_local_scope(report_packages):
    from nodeground.results import prepare_results, report_scope

    baseline, local, _ = report_packages
    standalone = prepare_results(baseline=baseline)
    assert standalone.attrs["evaluation_scope"] == {
        "mode": "lite", "datasets": ["cora", "texas"], "ratios": ["10-10-80", "50-25-25"],
        "indices": [0], "inferred": ["mode", "datasets", "ratios"],
    }
    combined = prepare_results(local, baseline=baseline)
    assert combined.attrs["evaluation_scope"] == {
        "mode": "lite", "datasets": ["cora"], "ratios": ["50-25-25"],
        "indices": [0], "inferred": ["mode", "datasets", "ratios"],
    }
    assert len(standalone) == 144 and len(combined) == 37
    assert {"gcn", "gcn@example"} <= set(combined.model_selector)
    local_result = combined[combined.model_selector.eq("gcn@example")].iloc[0]
    assert not local_result.performance_imputed
    assert local_result.effective_accuracy_test == 0.9
    assert local_result.effective_workflow_seconds == 3.0
    with pytest.raises(ValueError, match="selected cells were not attempted"):
        prepare_results(baseline=baseline, mode="full", datasets=["cora"], ratios=["50-25-25"])
    assert report_scope()["mode"] == "full"


@pytest.mark.parametrize("column,value", [
    ("accuracy_test", None), ("fit_seconds", None), ("fit_seconds", -1),
])
def test_successful_invalid_baseline_observations_are_rejected(report_packages, column, value):
    from nodeground.results import prepare_results

    baseline, _, _ = report_packages
    invalid = baseline.copy()
    selected = (invalid.method.eq("gcn") & invalid.variant.eq("hp_tuned")
                & invalid.dataset.eq("cora") & invalid.label_ratio.eq("50-25-25"))
    invalid.loc[selected, column] = value
    if column == "fit_seconds":
        invalid.loc[selected, "workflow_seconds"] = (
            invalid.loc[selected, "fit_seconds"] + invalid.loc[selected, "prediction_seconds"])
    with pytest.raises(ValueError, match="Successful run lacks"):
        prepare_results(baseline=invalid)


@pytest.mark.parametrize("missing_method,missing_variant", [
    ("fagcn", None), ("gcn", "hp_tuned"), (None, None),
])
def test_partial_baseline_checks_its_own_selected_cells(
    tmp_path, report_packages, missing_method, missing_variant,
):
    from nodeground.results import prepare_results, read_results

    baseline, local, request = report_packages
    missing = (baseline.dataset.eq("texas") if missing_method is None
               else baseline.method.eq(missing_method))
    if missing_variant is not None:
        missing &= baseline.variant.eq(missing_variant)
    write_package(tmp_path / "partial", baseline[~missing], [],
                  experiment_id="example", request=request, status="partial")
    partial = read_results(tmp_path / "partial")
    with pytest.raises(ValueError, match="Partial packages require explicit"):
        prepare_results(local, baseline=partial)
    options = {"mode": "lite", "datasets": ["cora"], "ratios": ["50-25-25"]}
    if missing_method is None:
        assert len(prepare_results(local, baseline=partial, **options)) == 37
    else:
        with pytest.raises(ValueError, match=f"first missing=.*{missing_method}"):
            prepare_results(local, baseline=partial, **options)


def test_report_exports_synthetic_observations_and_preserves_user_notes_on_rerun(tmp_path, capsys):
    from nodeground.analysis import leaderboard
    from nodeground.integrity import verify_artifacts
    from nodeground.models.registry import get_method_spec
    from nodeground.protocol import protocol
    from nodeground.report import generate_report
    from nodeground.results import prepare_results

    # One dataset and index; the declared reference pool is needed for cost ratios.
    rows = []
    for number, config in enumerate(protocol()["reference_configuration_ids"]):
        family, method, variant = config.split("/")
        rows.append(_result(
            family=family, method=method, variant=variant,
            display_name=get_method_spec(method).display_name,
            accuracy_test=0.75 + number / 1000, macro_f1_test=0.7,
            cross_entropy_test=0.5, fit_gpu_memory_bytes=1024,
            prediction_gpu_memory_bytes=2048,
        ))
    baseline = pd.DataFrame(rows)
    user = pd.DataFrame([_result(
        method="failed_model", display_name="Failed model", source="user",
        experiment_id="synthetic", status="oom", gpu_memory_applicable=True,
        accuracy_test=None, fit_seconds=None, prediction_seconds=None,
        workflow_seconds=None,
    )])
    results = prepare_results(user, baseline=baseline, mode="lite",
                              datasets=["cora"], ratios=["50-25-25"])
    failure = results[results.source.eq("user")].iloc[0]
    fallback = results[results.method.eq("gcn") & results.variant.eq("default")].iloc[0]
    assert failure.performance_imputed
    assert failure.performance_imputation_reason == "recorded_failure"
    assert failure.fit_memory_status == "imputed"
    assert failure.fit_memory_measurement_status == "recorded_failure"
    assert failure.effective_accuracy_test == fallback.effective_accuracy_test
    assert failure.effective_workflow_seconds == fallback.effective_workflow_seconds
    assert failure.effective_workflow_gpu_memory_bytes == fallback.effective_workflow_gpu_memory_bytes
    assert failure.cost_imputed and failure.workflow_memory_imputed
    board = leaderboard(results)
    output = tmp_path / "report"
    for _ in range(2):
        returned = generate_report(user, output=output, baseline=baseline, mode="lite",
                                   prepared=(results, board), figures=("elo", "workflow-pareto"), formats=("png",))
        terminal = capsys.readouterr().out
        assert ("Report summary (33 prepared result rows): failures=1, "
                "performance replacements=1, Pareto eligible=33/33.") in terminal
        assert terminal.rstrip().endswith(
            "Actual scope: Lite, cora, ratios=['50-25-25'], indices=[0]"
        )
        exported = pd.read_csv(output / "results.csv", float_precision="round_trip")
        saved_board = pd.read_csv(output / "leaderboard.csv", float_precision="round_trip")
        saved_board["pareto_exclusion_reason"] = saved_board.pareto_exclusion_reason.fillna("")
        pd.testing.assert_frame_equal(returned, board)
        pd.testing.assert_frame_equal(saved_board, board.reset_index(drop=True), check_dtype=False)
        scores = baseline.set_index(["method", "variant"]).accuracy_test.sort_index()
        for column in ("observed_accuracy_test", "effective_accuracy_test"):
            saved = exported[exported.source.eq("baseline")].set_index(
                ["method", "variant"])[column].sort_index()
            pd.testing.assert_series_equal(saved, scores, check_names=False)
        assert (output / "50-25-25" / "elo.png").stat().st_size > 0
        assert (output / "50-25-25" / "workflow-pareto.png").stat().st_size > 0
        exclusions = pd.read_csv(output / "pareto-exclusions.csv")
        assert exclusions.empty
        verify_artifacts(output / "report.json")
        notes = output / "notes.txt"
        if notes.exists():
            assert notes.read_text() == "User notes"
        else:
            notes.write_text("User notes")


def test_pretraining_overlap_uses_explicit_replacement():
    from nodeground.results import load_baseline, prepare_results

    baseline = load_baseline()
    baseline = baseline[baseline.dataset.eq("ogbn_arxiv") & baseline["index"].eq(0)
                        & baseline.label_ratio.eq("50-25-25")].copy()
    results = prepare_results(baseline=baseline, mode="lite",
                              datasets=["ogbn_arxiv"], ratios=["50-25-25"])
    overlap = results[results.method.isin(("gvt", "graphany_arxiv"))]
    fallback = results[results.method.eq("gcn") & results.variant.eq("default")].iloc[0]
    assert set(overlap.method) == {"gvt", "graphany_arxiv"}
    assert overlap.status.eq("ok").all()
    assert overlap.performance_imputation_reason.eq("pretraining_overlap").all()
    assert overlap.effective_accuracy_test.eq(fallback.effective_accuracy_test).all()
    assert overlap.effective_workflow_seconds.eq(fallback.effective_workflow_seconds).all()
    assert overlap.cost_imputed.all()
    baseline.loc[baseline.method.eq("gvt"), "accuracy_test"] = None
    with pytest.raises(ValueError, match="Successful run lacks required metrics"):
        prepare_results(baseline=baseline, mode="lite",
                        datasets=["ogbn_arxiv"], ratios=["50-25-25"])


def test_predictive_figure_markers_follow_configuration_and_task(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    from nodeground.report import _register_models, _render_figures
    from nodeground.reporting import catalog
    from nodeground.results import prepare_results

    rows = []
    for dataset in ("london", "penn94"):
        identity = {"method": "probe", "display_name": "Probe", "source": "user",
                    "experiment_id": "markers", "gpu_memory_applicable": False,
                    "dataset": dataset}
        rows.extend([
            _result(**identity, variant="default", status="oom", accuracy_test=None,
                    fit_seconds=None, prediction_seconds=None, workflow_seconds=None),
            _result(**identity, variant="hp_tuned", auroc_test=0.8,
                    class1_precision_test=0.8, binary_cross_entropy_test=0.5,
                    macro_f1_test=0.8, cross_entropy_test=0.5),
        ])
    results = prepare_results(pd.DataFrame(rows), mode="lite",
                              datasets=["london", "penn94"], ratios=["50-25-25"])
    # Reuse the supplied board here; bootstrap behavior is tested separately.
    board = results.groupby(
        ["label_ratio", "method", "display_name", "variant"], as_index=False,
    ).performance_imputed.mean().rename(columns={"performance_imputed": "performance_imputed_pct"})
    board.performance_imputed_pct *= 100
    captured = {}
    names = {"GCNII", "NAGphormer", "Probe [markers]"}

    def capture_labels(figure, path, **kwargs):
        labels = {text.get_text().replace("\n", " ") for text in figure.findobj(Text)}
        captured[path.stem] = {label for label in labels if label.rstrip("*") in names}

    monkeypatch.setattr(Figure, "savefig", capture_labels)
    with catalog.method_context():
        _, radar_ids = _register_models(results, ("gcn2", "nagphormer", "probe@markers"))
        _, _, omitted = _render_figures(
            results, board, output=tmp_path, indices=(0,), local_ids={"run_probe@markers"},
            figures=("metric-ranks-binary", "metric-ranks-multiclass", "subgroup-rank-matrix",
                     "subgroup-rank-radar", "pairwise-winrate"),
            formats=("png",), details=False, selected_radar_ids=radar_ids, comparison_note=None,
        )
    assert not omitted
    assert captured["metric-ranks-binary"] == {"GCNII", "NAGphormer*", "Probe [markers]"}
    assert captured["metric-ranks-multiclass"] == {"GCNII*", "NAGphormer", "Probe [markers]"}
    for figure in ("subgroup-rank-matrix", "subgroup-rank-radar", "pairwise-winrate"):
        assert captured[figure] == {"GCNII*", "NAGphormer*", "Probe [markers]"}
