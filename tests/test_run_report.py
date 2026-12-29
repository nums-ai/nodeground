"""Train a tiny real GCN through the CLI, then read and report its saved package."""
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from nodeground import cli
from nodeground.integrity import sha256, verify_artifacts
from nodeground.package import load_package


@pytest.mark.parametrize("fail_render", [False, True], ids=["resume-report", "retry-render"])
def test_real_gcn_run_package_report_and_resume(tmp_path, tiny_graph, monkeypatch, capsys, fail_render):
    import torch
    from nodeground.data import load
    from nodeground.runtime import cell_worker, execution, preparation

    # A small graph keeps the real training/package/report flow suitable for CI.
    tiny_graph.y = torch.tensor([0, 1, 0, 1, 2, 2])
    monkeypatch.setattr(load, "build_load_dataset_kwargs_from_args", lambda *a, **k: {})
    monkeypatch.setattr(load, "load_dataset", lambda *a, **k: tiny_graph.clone())
    monkeypatch.setattr(preparation, "prepare_cell_assets", lambda *a, **k: None)
    spawned = execution.subprocess.run
    cells = []

    def execute(command, **kwargs):
        if "nodeground.runtime.cell_worker" not in command:
            return spawned(command, **kwargs)
        request = Path(command[-1])
        cells.append(request)
        cell_worker.evaluate(json.loads(request.read_text()), request.parent)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(execution.subprocess, "run", execute)
    config = tmp_path / "quickstart.json"
    config.write_text(json.dumps({
        "common": {"predictor_max_epochs": 1, "predictor_patience": 1},
        "methods": {"gcn": {"hidden_dim": 8, "num_layers": 1}},
        "search_spaces": {"gcn": {
            "hidden_dim": {"kind": "choice", "values": [4]},
            "num_layers": {"kind": "choice", "values": [1]},
            "predictor_max_epochs": {"kind": "choice", "values": [1]},
            "predictor_patience": {"kind": "choice", "values": [1]},
        }},
    }))
    output = tmp_path / "experiment"
    arguments = ["run", "--methods", "gcn", "--experiment", "tiny-pipeline",
                 "--datasets", "cora", "--ratios", "50-25-25", "--mode", "lite",
                 "--device", "cpu", "--search-budget", "2", "--config", str(config),
                 "--output", str(output)]
    cli.main(arguments)
    package = load_package(output, require_complete=True)
    # Freeze the schema observed at the pinned HF release, independently of
    # the current writer/reader constants. Row counts and values may differ.
    contract = json.loads((Path(__file__).parent / "fixtures/hf-package-v1-schema.json").read_text())
    assert package.manifest["schema_version"] == contract["schema_version"]
    assert set(contract["manifest_keys"]) <= set(package.manifest)
    assert set(package.manifest["request"]) == set(contract["request_keys"])
    assert set(package.manifest["request"]["scope"]) == set(contract["scope_keys"])
    for name, expected in contract["tables"].items():
        schema = pq.read_schema(output / name)
        dtypes = {c["name"]: c["numpy_type"] for c in json.loads(schema.metadata[b"pandas"])["columns"]}
        actual = [{"name": f.name, "type": str(f.type), "nullable": f.nullable,
                   "pandas_dtype": dtypes[f.name]} for f in schema]
        assert actual == expected
    assert set(package.results.variant) == {"default", "hp_tuned"}
    assert len(package.trials) == 2 and package.results.status.eq("ok").all()
    # Default may have a null selected_trial_id in the shared/HF contract.
    # Tuned must point to the actual recorded search winner.
    tuned = package.results.set_index("variant").loc["hp_tuned"]
    selected = package.trials.set_index("trial_id").loc[tuned.selected_trial_id]
    assert bool(selected.selected)
    assert json.loads(tuned.hyperparameters_json) == json.loads(selected.hyperparameters_json)
    hashes = {name: sha256(output / name) for name in ("manifest.json", "results.parquet", "trials.parquet")}
    request = (output / "run.json").read_bytes()

    report_output = output / "report"
    if fail_render:
        from nodeground import report

        def interrupted_render(*args, **kwargs):
            raise RuntimeError("render stopped after table export")

        with monkeypatch.context() as patch:
            patch.setattr(report, "_render_figures", interrupted_render)
            with pytest.raises(SystemExit) as error:
                cli.main([*arguments, "--report"])
        assert error.value.code == 2 and "report-retry" in capsys.readouterr().err
        assert (report_output / "results.csv").is_file()
        assert not (report_output / "report.json").exists()
        assert hashes == {name: sha256(output / name) for name in hashes}
        report_output = output / "report-retry"
        cli.main(["report", "--results", str(output), "--output", str(report_output)])
    else:
        cli.main([*arguments, "--report"])
    assert len(cells) == 1
    assert hashes == {name: sha256(output / name) for name in hashes}
    assert (output / "run.json").read_bytes() == request
    metadata = json.loads((report_output / "report.json").read_text())
    assert metadata["schema_version"] == "nodeground.report.v1"
    assert metadata["analysis_protocol"] == "nodeground.analysis.v1"
    assert metadata["evaluation_scope"]["datasets"] == ["cora"]
    assert metadata["indices"] == [0]
    artifacts = metadata["user_input"]["artifact"]["packages"]
    assert len(artifacts) == 1 and artifacts[0]["manifest_sha256"] == hashes["manifest.json"]
    assert (report_output / "50-25-25/elo.pdf").is_file()
    verify_artifacts(output / "experiment.json")
    verify_artifacts(report_output / "report.json")
