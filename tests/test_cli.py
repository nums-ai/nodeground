"""Public configuration, execution and output ownership contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from nodeground import cli
from nodeground.package import load_package
from nodeground.runtime import execution


@pytest.mark.parametrize("command", [
    ["cache", "fetch", "--repo", "nums-ai/nodeground"],
    ["report", "--baseline-hf", "nums-ai/nodeground", "--output", "report"],
])
@pytest.mark.parametrize("options, expected", [([], "v1"), (["--revision", "custom"], "custom")])
def test_hf_download_revision(monkeypatch, command, options, expected):
    from nodeground import cache

    class FetchCalled(Exception):
        pass

    def fetch(repo, *, revision, **kwargs):
        assert repo == "nums-ai/nodeground"
        assert revision == expected
        raise FetchCalled

    monkeypatch.setattr(cache, "fetch_package", fetch)
    with pytest.raises(FetchCalled):
        cli.main(command + options)


def test_prepare_resolves_run_assets_without_model_execution(monkeypatch):
    pytest.importorskip("torch_geometric")
    from nodeground.data import load, split_artifacts
    from nodeground.models.foundation import assets

    prepared = []
    monkeypatch.setattr(split_artifacts, "ensure_benchmark_split_release",
                        lambda benchmark: prepared.append(("splits", benchmark)))
    monkeypatch.setattr(load, "prepare_dataset",
                        lambda dataset: prepared.append(("dataset", dataset)))

    def model_assets(method, args):
        assert args.device == "cuda:0"
        prepared.append(("model", method))

    monkeypatch.setattr(assets, "prepare_foundation_assets", model_assets)
    cli.main(["prepare", "--datasets", "cora", "texas", "--methods", "gcn", "nodepfn",
              "--device", "cuda:0"])
    assert prepared == [("splits", "v1"), ("dataset", "cora"), ("dataset", "texas"),
                        ("model", "gcn"), ("model", "nodepfn")]


def test_methods_and_configuration_export_work_without_torch(tmp_path):
    script = """
import json, sys
class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('Inspection requires model dependencies')
sys.meta_path.insert(0, BlockTorch())
from nodeground import cli
from nodeground.models import Model, ModelContext, Predictions
from nodeground.runtime.execution import list_methods
import nodeground.report
methods = list_methods()
assert methods and len({row['method'] for row in methods}) == len(methods)
assert {row['family'] for row in methods} == {'supervised', 'foundation'}
for row in methods:
    details = list_methods(row['method'])
    assert 'defaults' in details and 'search_space' in details
cli.main(['methods', '--method', 'gcn', '--output', sys.argv[1]])
config = json.load(open(sys.argv[1]))
details = list_methods('gcn')
assert config['methods']['gcn'] == details['defaults']
assert list(config['search_spaces']['gcn']) == [d['name'] for d in details['search_space']]
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "gcn.json")], check=True)


@pytest.fixture
def bash_recipe(tmp_path, monkeypatch):
    executable = tmp_path / "bin" / "uv"
    executable.parent.mkdir()
    capture = tmp_path / "commands.jsonl"
    executable.write_text(f"#!{sys.executable}\n" + r"""
import json, os, sys
from pathlib import Path
argv = sys.argv[1:]
position = argv.index('nodeground')
command, arguments = argv[position + 1], argv[position + 2:]
options = {}
for index, argument in enumerate(arguments):
    if argument.startswith('--'):
        end = next((n for n in range(index + 1, len(arguments))
                    if arguments[n].startswith('--')), len(arguments))
        options[argument] = arguments[index + 1:end]
record = {'argv': argv, 'command': command, 'options': options}
if command == 'methods':
    from nodeground.runtime.execution import list_methods
    print(json.dumps(list_methods(options['--method'][0])))
if command == 'run':
    record['config'] = (json.loads(Path(options['--config'][0]).read_text())
                        if '--config' in options else {})
    output = Path(options['--output'][0])
    cell = output / 'cells' / 'example'
    cell.mkdir(parents=True, exist_ok=True)
    (output / 'manifest.json').write_text(json.dumps({
        'status': os.environ.get('NODEGROUND_TEST_MANIFEST_STATUS', 'complete'),
        'metadata': {'expected_cells': 1, 'completed_cells': 1}}))
    (cell / 'cell.json').write_text(json.dumps({'results': [
        {'status': os.environ.get('NODEGROUND_TEST_RESULT_STATUS', 'ok')}], 'trials': []}))
    (cell / 'execution.log').write_text('simulated model execution\n')
with open(os.environ['NODEGROUND_TEST_COMMANDS'], 'a') as stream:
    stream.write(json.dumps(record) + '\n')
""")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(executable.parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("NODEGROUND_TEST_COMMANDS", str(capture))

    def run(script, *arguments, status="ok", manifest_status="complete"):
        capture.write_text("")
        monkeypatch.setenv("NODEGROUND_TEST_RESULT_STATUS", status)
        monkeypatch.setenv("NODEGROUND_TEST_MANIFEST_STATUS", manifest_status)
        result = subprocess.run(["bash", str(script), *map(str, arguments)],
                                capture_output=True, text=True)
        calls = [json.loads(line) for line in capture.read_text().splitlines()]
        return result, calls

    return run


def test_baseline_script_covers_registered_models_and_full_scope(tmp_path, bash_recipe):
    from nodeground.models.registry import get_method_specs
    from nodeground.runtime.preflight import validate_model_settings

    root = Path(__file__).resolve().parents[1] / "scripts"
    script = root / "run_baseline.sh"
    benchmark = json.loads((root / "benchmark.json").read_text())
    methods = [spec.canonical_name for spec in get_method_specs()]
    assert set(methods) == set(benchmark["search_budgets"])
    for method in methods:
        result, calls = bash_recipe(script, "--method", method, "--output", tmp_path / method,
                                    "--device", "cpu")
        assert result.returncode == 0, result.stderr
        run = next(call for call in calls if call["command"] == "run")
        assert [call["command"] for call in calls] == ["run", "verify"]
        assert run["argv"][:6] == ["run", "--project", str(root.parent),
                                     "--locked", "--extra", "benchmark"]
        assert run["options"]["--methods"] == [method]
        assert run["options"]["--datasets"] == benchmark["datasets"]
        assert run["options"]["--ratios"] == benchmark["ratios"]
        assert run["options"]["--mode"] == ["full"]
        assert run["options"]["--search-budget"] == [str(benchmark["search_budgets"][method])]
        assert "--config" not in run["options"] and run["config"] == {}
        args = validate_model_settings(method, options={}, search_overrides={})
        if method == "g2tfm":
            assert args.g2tfm_amp is True
    result, calls = bash_recipe(script, "--method", "all", "--output", tmp_path / "all",
                                "--device", "cpu", status="runtime_failure")
    assert result.returncode == 0, result.stderr
    run = next(call for call in calls if call["command"] == "run")
    assert run["options"]["--methods"] == list(benchmark["search_budgets"])
    assert run["options"]["--search-budget"] == ["201"]
    assert run["options"]["--datasets"] == benchmark["datasets"]
    assert run["options"]["--ratios"] == benchmark["ratios"]
    assert "--config" not in run["options"] and run["config"] == {}
    scope = execution._package_request({
        "methods": run["options"]["--methods"], "mode": run["options"]["--mode"][0],
        "search_budget": int(run["options"]["--search-budget"][0]),
        "datasets": run["options"]["--datasets"], "ratios": run["options"]["--ratios"],
    })["scope"]
    assert scope["indices"] == benchmark["indices"]
    assert sum(map(len, scope["variants"].values())) == 36


def test_baseline_script_bounds_smoke_and_validates_overrides(tmp_path, bash_recipe):
    from nodeground.models.registry import get_method_specs
    from nodeground.models.settings import inspect_method_settings
    from nodeground.runtime.preflight import validate_model_settings

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_baseline.sh"
    for spec in get_method_specs():
        method = spec.canonical_name
        result, calls = bash_recipe(script, "--method", method, "--smoke",
                                    "--output", tmp_path / method, "--device", "cpu")
        assert result.returncode == 0, result.stderr
        run = next(call for call in calls if call["command"] == "run")
        assert run["options"]["--datasets"] == ["texas"]
        assert run["options"]["--ratios"] == ["50-25-25"]
        assert run["options"]["--mode"] == ["lite"]
        assert int(run["options"]["--search-budget"][0]) <= 2
        config = run["config"]
        settings = config.get("methods", {}).get(method, {})
        space = config.get("search_spaces", {}).get(method, {})
        resolved = validate_model_settings(
            method, options={**config.get("common", {}), **settings}, search_overrides=space)
        declarations = inspect_method_settings(method)
        limits = {"predictor_max_epochs": 3, "predictor_patience": 2,
                  "polynormer_local_epochs": 1, "nodepfn_n_ensemble": 1,
                  "node4all_feature_budget": 32768}
        expected_settings = {key: value for key, value in limits.items()
                             if key in declarations["defaults"]}
        expected_space = {dim["name"]: {"kind": "choice", "values": [limits[dim["name"]]]}
                          for dim in declarations["search_space"] if dim["name"] in limits}
        assert settings == expected_settings
        assert space == expected_space
        assert [dim.name for dim in resolved.hp_search_space] == [
            dim["name"] for dim in declarations["search_space"]]
    override = tmp_path / "local.json"
    override.write_text(json.dumps({"methods": {"nodepfn": {
        "nodepfn_subprocess_python": "/local/python", "nodepfn_n_ensemble": 32}}}))
    arguments = ("--method", "nodepfn", "--smoke", "--config", override,
                 "--output", tmp_path / "override", "--device", "cpu")
    result, calls = bash_recipe(script, *arguments)
    assert result.returncode == 0, result.stderr
    settings = next(call for call in calls if call["command"] == "run")["config"]["methods"]["nodepfn"]
    assert settings["nodepfn_subprocess_python"] == "/local/python"
    assert settings["nodepfn_n_ensemble"] == 1
    result, calls = bash_recipe(script, "--method", "nodepfn", "--config", override,
                                "--output", tmp_path / "full-override", "--device", "cpu")
    assert result.returncode == 0, result.stderr
    assert next(call for call in calls if call["command"] == "run")["config"] == json.loads(
        override.read_text())
    override.write_text(json.dumps({"methods": {"gcn": {"hidden_dim": 16}}}))
    result, calls = bash_recipe(script, *arguments)
    assert result.returncode != 0 and not calls
    result, calls = bash_recipe(script, "--method", "gcn", "--smoke",
                                "--output", tmp_path / "failed", status="runtime_failure")
    assert result.returncode != 0
    assert next(call for call in calls if call["command"] == "run")
    result, calls = bash_recipe(script, "--method", "gcn", "--output", tmp_path / "partial", "--report",
                                manifest_status="partial")
    assert result.returncode != 0
    assert [call["command"] for call in calls] == ["run"]
    result, calls = bash_recipe(script, "--method", "gcn", "--output", tmp_path / "with-report", "--report")
    assert result.returncode == 0, result.stderr
    assert [call["command"] for call in calls] == ["run", "verify", "report"]
    assert calls[-1]["options"]["--results"] == [str(tmp_path / "with-report")]
    result, calls = bash_recipe(script, "--method", "all", "--output", tmp_path / "dry", "--dry-run")
    assert result.returncode == 0 and not calls
    assert "Config overrides" in result.stdout and "nodeground run --methods" in result.stdout


@pytest.fixture
def custom_model(tmp_path):
    path = tmp_path / "model.py"
    path.write_text(
        "from nodeground.models import Model, Predictions\n"
        "from nodeground.models.settings import MethodSettings\n"
        "class Custom(Model):\n"
        "    method_family = 'foundation'\n"
        "    settings = MethodSettings({'width': 8})\n"
        "    def __init__(self, width): self.width = width\n"
        "    def predict(self, data, context): return Predictions(logits=None)\n"
    )
    return f"{path}:Custom"


def run_arguments(custom_model, output):
    return [
        "run", "--wrapper", custom_model, "--method", "custom", "--name", "Custom",
        "--experiment", "example", "--datasets", "cora", "--ratios", "50-25-25",
        "--output", str(output),
    ]


@pytest.fixture
def recorded_worker(monkeypatch):
    state = SimpleNamespace(calls=[], status="ok", spawn=subprocess.run)

    def worker(command, **kwargs):
        request = Path(command[-1])
        options = json.loads(request.read_text())
        state.calls.append(request)
        state.command, state.environment = command, kwargs.get("env")
        model = execution.model_info(options)
        row = {
            **{key: options[key] for key in ("method", "dataset", "label_ratio", "index")},
            "experiment_id": options["experiment"], "display_name": model["display_name"],
            "family": model["family"], "variant": model["variants"][0], "source": model["source"],
            "status": state.status, "accuracy_test": 0.75 if state.status == "ok" else None,
            "fit_seconds": 1.0, "prediction_seconds": 2.0, "workflow_seconds": 3.0,
            "gpu_memory_applicable": False,
        }
        execution._write_json(request.parent / "cell.json", {"results": [row], "trials": []}, checksum=True)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(execution.subprocess, "run", worker)
    return state


def test_run_and_resume_rebuild_results_without_repeating_cells(
    tmp_path, custom_model, recorded_worker, capsys, monkeypatch,
):
    (tmp_path / "nodeground").mkdir()
    (tmp_path / "nodeground" / "__init__.py").write_text(
        "raise AssertionError('Model folder must not shadow the worker runtime')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    output = tmp_path / "run"
    arguments = run_arguments(custom_model, output)
    cli.main(arguments)
    recorded_worker.spawn(
        [*recorded_worker.command[:recorded_worker.command.index("-m")], "-c",
         "from nodeground.runtime import cell_worker"],
        env=recorded_worker.environment, cwd=tmp_path, capture_output=True, check=True,
    )
    first = load_package(output, require_complete=True)
    cell = recorded_worker.calls[0].parent / "cell.json"
    original_cell = cell.read_bytes()
    assert first.results.accuracy_test.tolist() == [0.75]
    assert first.trials.empty

    (output / "results.parquet").unlink()
    cli.main(arguments)
    assert len(recorded_worker.calls) == 1 and cell.read_bytes() == original_cell
    pd.testing.assert_frame_equal(load_package(output, require_complete=True).results, first.results)

    payload = json.loads(original_cell)
    payload["results"][0]["accuracy_test"] = 0.95
    cell.write_text(json.dumps(payload))
    saved = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2
    assert "Completed cell checksum mismatch" in capsys.readouterr().err
    assert len(recorded_worker.calls) == 1
    assert saved == {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    pd.testing.assert_frame_equal(load_package(output, require_complete=True).results, first.results)


@pytest.mark.parametrize("checkpoint", ["cell_completed", "failure_archived"])
def test_resume_recovers_cells_interrupted_before_export(
    tmp_path, custom_model, recorded_worker, monkeypatch, checkpoint,
):
    output = tmp_path / "run"
    arguments = run_arguments(custom_model, output)
    export = execution._export
    if checkpoint == "failure_archived":
        recorded_worker.status = "runtime_failure"
        cli.main(arguments)
        recorded_worker.status = "ok"
        arguments.append("--retry-failures")

    def interrupted_export(cells, destination):
        interrupted = (any(cells.glob("*/cell.json")) if checkpoint == "cell_completed"
                       else any(cells.glob("*/attempts/*/cell.json")))
        if interrupted:
            raise RuntimeError("Process stopped before export")
        return export(cells, destination)

    monkeypatch.setattr(execution, "_export", interrupted_export)
    with pytest.raises(RuntimeError, match="Process stopped before export"):
        cli.main(arguments)
    monkeypatch.setattr(execution, "_export", export)
    cli.main(arguments)
    assert load_package(output, require_complete=True).results.accuracy_test.tolist() == [0.75]
    assert len(recorded_worker.calls) == (1 if checkpoint == "cell_completed" else 2)


@pytest.mark.parametrize("source", ["native", "user"])
def test_resume_uses_code_and_settings_without_pinning_installed_versions(
    tmp_path, custom_model, recorded_worker, monkeypatch, capsys, source,
):
    from importlib.metadata import version

    from nodeground.runtime import preflight
    from nodeground.runtime.model_source import verify_model_source

    distribution = tmp_path / "packages" / "nodeground_contract_dep-1.0.dist-info"
    distribution.mkdir(parents=True)
    metadata = distribution / "METADATA"
    metadata.write_text("Name: nodeground-contract-dep\nVersion: 1.0\n")
    monkeypatch.syspath_prepend(str(distribution.parent))
    monkeypatch.setattr(preflight, "preflight_native_class", lambda method: None)
    helper = tmp_path / "helper.py"
    helper.write_text("WIDTH = 8\n")
    output = tmp_path / "run"
    arguments = (run_arguments(custom_model, output) if source == "user" else [
        "run", "--methods", "gcn", "--experiment", "example", "--datasets", "cora",
        "--ratios", "50-25-25", "--output", str(output),
    ])
    assert version("nodeground-contract-dep") == "1.0"
    cli.main(arguments)

    metadata.write_text("Name: nodeground-contract-dep\nVersion: 2.0\n")
    assert version("nodeground-contract-dep") == "2.0"
    cli.main(arguments)
    assert len(recorded_worker.calls) == 1
    assert load_package(output, require_complete=True).results.accuracy_test.tolist() == [0.75]

    if source == "user":
        request = json.loads(recorded_worker.calls[0].read_text())
        verify_model_source(request)
        helper.write_text("WIDTH = 16\n")
        with pytest.raises(RuntimeError, match="Model sources changed"):
            verify_model_source(request)
        saved = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
        with pytest.raises(SystemExit) as error:
            cli.main(arguments)
        assert error.value.code == 2
        assert "different code/settings" in capsys.readouterr().err
        assert len(recorded_worker.calls) == 1
        assert saved == {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}


@pytest.mark.parametrize("status", ["ok", "runtime_failure"])
def test_run_report_reloads_verified_package_and_resume_does_not_retrain(
    tmp_path, custom_model, recorded_worker, monkeypatch, status,
):
    from nodeground import report
    from nodeground.integrity import sha256, verify_artifacts

    recorded_worker.status = status
    output = tmp_path / "run"
    arguments = run_arguments(custom_model, output)
    verified = []
    load = execution.load_package

    def verify(*args, **kwargs):
        package = load(*args, **kwargs)
        verified.append(kwargs.get("require_complete"))
        return package

    monkeypatch.setattr(execution, "load_package", verify)
    cli.main(arguments)
    assert verified == [True]
    hashes = {name: sha256(output / name) for name in ("manifest.json", "results.parquet", "trials.parquet")}
    request = (output / "run.json").read_bytes()
    generated = []

    def generate(frame, *, output):
        artifact = frame.attrs["input_artifact"]["packages"][0]
        assert artifact["status"] == "complete"
        assert artifact["manifest_sha256"] == hashes["manifest.json"]
        assert frame.status.tolist() == [status]
        generated.append(output)

    monkeypatch.setattr(report, "generate_report", generate)
    cli.main([*arguments, "--report"])
    assert generated == [output / "report"]
    assert len(recorded_worker.calls) == 1 and verified == [True, True]
    assert (output / "run.json").read_bytes() == request
    assert "report" not in json.loads(request)
    assert hashes == {name: sha256(output / name) for name in hashes}
    verify_artifacts(output / "experiment.json")


def test_report_failure_preserves_complete_package_and_explains_retry(
    tmp_path, custom_model, recorded_worker, monkeypatch, capsys,
):
    from nodeground import report
    from nodeground.integrity import verify_artifacts

    def failed_report(*args, **kwargs):
        raise RuntimeError("plot failure")

    monkeypatch.setattr(report, "generate_report", failed_report)
    output = tmp_path / "run"
    with pytest.raises(SystemExit) as error:
        cli.main([*run_arguments(custom_model, output), "--report"])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "Run output retained" in message and "report generation failed: plot failure" in message
    assert "nodeground report --results" in message
    assert load_package(output, require_complete=True).manifest["status"] == "complete"
    assert len(recorded_worker.calls) == 1
    verify_artifacts(output / "experiment.json")


def test_interrupted_run_keeps_partial_package_without_generating_report(
    tmp_path, custom_model, monkeypatch,
):
    from nodeground import report

    monkeypatch.setattr(execution.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
    reports = []
    monkeypatch.setattr(report, "generate_report", lambda *a, **k: reports.append(k))
    output = tmp_path / "run"
    with pytest.raises(SystemExit) as error:
        cli.main([*run_arguments(custom_model, output), "--report"])
    assert error.value.code == 2 and not reports
    assert load_package(output).manifest["status"] == "partial"
    assert not (output / "report").exists()


def test_invalid_configuration_creates_no_output(tmp_path, custom_model, capsys):
    output = tmp_path / "run"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"methods": {"custom": {"unknown_setting": 1}}}))
    with pytest.raises(SystemExit) as error:
        cli.main([*run_arguments(custom_model, output), "--config", str(config), "--report"])
    assert error.value.code == 2
    assert "unknown_setting" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("method,dimension", [("graphpfn", "graphpfn_pca_dim"), ("gvt", "rgvt_depth")])
def test_foundation_choice_search_normalizes_kind_and_preserves_values(method, dimension):
    from nodeground.runtime.preflight import validate_model_settings

    values = [64, 0] if method == "graphpfn" else [8, 1]
    args = validate_model_settings(
        method, options={}, search_overrides={dimension: {"kind": " Choice ", "values": values}},
    )
    assert args.hp_search_space[0].kind == "choice"
    assert args.hp_search_space[0].values == values


@pytest.mark.parametrize("method,dimension", [("graphpfn", "graphpfn_pca_dim"), ("gvt", "rgvt_depth")])
@pytest.mark.parametrize("kind", ["randint", "uniform", "loguniform"])
def test_foundation_nonchoice_search_creates_no_output(
    tmp_path, monkeypatch, capsys, method, dimension, kind,
):
    from nodeground.runtime import preflight

    monkeypatch.setattr(preflight, "preflight_native_class",
                        lambda method: pytest.fail("Invalid search reached model imports"))
    output = tmp_path / "run"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"search_spaces": {
        method: {dimension: {"kind": kind, "low": 1, "high": 8}},
    }}))
    with pytest.raises(SystemExit) as error:
        cli.main([
            "run", "--methods", method, "--experiment", "example", "--datasets", "cora",
            "--search-budget", "2", "--config", str(config), "--output", str(output),
        ])
    assert error.value.code == 2
    assert "requires kind='choice'" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("method", ["graphpfn", "g2tfm"])
@pytest.mark.parametrize("configured,allowed", [("auto", True), ("", True), ("cpu", True), ("cuda:0", False)])
def test_external_device_configuration_is_checked_before_execution(
    tmp_path, monkeypatch, capsys, recorded_worker, method, configured, allowed,
):
    from nodeground.runtime import preflight

    # The CLI boundary needs only device identity; model imports and workers are isolated below.
    def device(value):
        kind, separator, index = str(value).partition(":")
        return SimpleNamespace(type=kind, index=int(index) if separator else None)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=device))
    imported = []
    monkeypatch.setattr(preflight, "preflight_native_class", imported.append)
    prefix = method.upper()
    env_file = tmp_path / f"{method}.env"
    env_file.write_text(f"{prefix}_DEVICE={configured}\n")
    monkeypatch.setenv(f"{prefix}_ENV_FILE", str(env_file))
    monkeypatch.delenv(f"{prefix}_DEVICE", raising=False)
    output = tmp_path / "run"
    arguments = [
        "run", "--methods", method, "--experiment", "example", "--datasets", "cora",
        "--ratios", "50-25-25", "--device", "cpu", "--output", str(output),
    ]
    if allowed:
        cli.main(arguments)
        assert imported == [method]
        assert len(recorded_worker.calls) == 1
        assert load_package(output, require_complete=True).results.status.tolist() == ["ok"]
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(arguments)
        assert error.value.code == 2
        assert f"Set {prefix}_DEVICE=auto" in capsys.readouterr().err
        assert not imported and not recorded_worker.calls and not output.exists()


def test_external_device_equivalence_does_not_initialize_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    from nodeground.models.foundation.external import configured_device

    def forbidden_cuda_probe(*args, **kwargs):
        pytest.fail("Device validation initialized or inspected CUDA")

    monkeypatch.setattr(torch.cuda, "current_device", forbidden_cuda_probe)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden_cuda_probe)
    for configured, requested in (("cpu", "cpu:0"), ("cpu:0", "cpu"), ("cuda", "cuda:0"), ("cuda:0", "cuda")):
        assert configured_device({"DEVICE": configured}, environment_key="DEVICE",
                                 run_device=torch.device(requested)) == requested
    for configured, requested in (("cuda:1", "cuda:0"), ("cuda", "cuda:1"), ("cpu", "cuda:0")):
        with pytest.raises(ValueError, match="Set DEVICE=auto"):
            configured_device({"DEVICE": configured}, environment_key="DEVICE", run_device=requested)


def test_existing_user_files_are_preserved(tmp_path, custom_model, monkeypatch, capsys):
    output = tmp_path / "run"
    output.mkdir()
    note = output / "notes.txt"
    note.write_bytes(b"keep these notes\x00\n")

    def forbidden_worker(*args, **kwargs):
        pytest.fail("An unrelated output directory reached the worker")

    monkeypatch.setattr(execution.subprocess, "run", forbidden_worker)
    with pytest.raises(SystemExit) as error:
        cli.main(run_arguments(custom_model, output))
    assert error.value.code == 2
    assert "not a NodeGround run" in capsys.readouterr().err
    assert list(output.iterdir()) == [note]
    assert note.read_bytes() == b"keep these notes\x00\n"


def test_custom_settings_resolve_constructor_search_and_variants(tmp_path, custom_model):
    from nodeground.models.settings import MethodSettings
    from nodeground.runtime.hparam_search import SearchDimension
    from nodeground.runtime.model_source import external_model
    from nodeground.runtime.preflight import validate_model_settings

    class Custom:
        settings = MethodSettings(
            {"width": 8}, (SearchDimension("width", "choice", values=(4, 8)),),
        )

        def __init__(self, width):
            self.width = width

    arguments = validate_model_settings(
        "custom", options={"width": 16}, model_cls=Custom,
        search_overrides={"width": {"kind": "choice", "values": [8, 16]}},
    )
    assert Custom(width=arguments.width).width == 16
    assert list(arguments.hp_search_space[0].values) == [8, 16]

    own_model = tmp_path / "own_search.py"
    own_model.write_text(
        "from nodeground.models import Model, Predictions\n"
        "from nodeground.models.settings import MethodSettings\n"
        "class OwnSearch(Model):\n"
        "    settings = MethodSettings({'width': 8})\n"
        "    def __init__(self, width): self.width = width\n"
        "    def predict(self, data, context): return Predictions(logits=None)\n"
    )
    wrapper = f"{own_model}:OwnSearch"
    identity = {"method": "custom", "name": "Custom", "family": None}
    tuned = external_model(wrapper, **identity, variant="hp_tuned", search_budget=1)
    assert tuned["model"]["variants"] == ["hp_tuned"]
    for budget, expected in ((1, ["default"]), (2, ["default", "hp_tuned"])):
        assert external_model(wrapper, **identity, variant=None,
                              search_budget=budget)["model"]["variants"] == expected
    with pytest.raises(ValueError, match="Explicit variants require --search-budget 1"):
        external_model(wrapper, **identity, variant="hp_tuned", search_budget=2)
    for model, variant in ((wrapper, "canonical"), (custom_model, "hp_tuned")):
        with pytest.raises(ValueError, match="Variant does not match the model family"):
            external_model(model, **identity, variant=variant, search_budget=1)


def test_custom_loader_uses_current_source_and_keeps_model_imports_isolated(tmp_path):
    import os
    import py_compile

    from nodeground.integrity import sha256
    from nodeground.models import Model, Predictions
    from nodeground.runtime.model_source import load_model_class

    source = (
        "from importlib import import_module\n"
        "from nodeground.models import Model, Predictions\n"
        "OFFSET = 1\n"
        "class Custom(Model):\n"
        "    def __init__(self): self.value = import_module('helper').VALUE\n"
        "    def predict(self, data, context):\n"
        "        return Predictions(logits=(OFFSET, self.value,\n"
        "            import_module('helper').VALUE, import_module('helpers').value()))\n"
    )
    folders = [tmp_path / name for name in ("first", "second")]
    for root, values in zip(folders, ((1, 1, 1), (3, 7, 9)), strict=True):
        (root / "helpers").mkdir(parents=True)
        (root / "model.py").write_text(source.replace("OFFSET = 1", f"OFFSET = {values[0]}"))
        (root / "helper.py").write_text(f"VALUE = {values[1]}\n")
        (root / "helpers" / "__init__.py").write_text(
            "def value():\n    from .nested import VALUE\n    return VALUE\n"
        )
        (root / "helpers" / "nested.py").write_text(f"VALUE = {values[2]}\n")
    first = folders[0]
    (first / "nodeground").mkdir()
    (first / "nodeground" / "__init__.py").write_text(
        "raise AssertionError('Shared NodeGround package was re-imported')\n"
    )
    old_hash = sha256(first / "model.py")
    for path in (first / "model.py", first / "helper.py", first / "helpers" / "nested.py"):
        py_compile.compile(str(path), doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
        stat = path.stat()
        original = path.read_bytes()
        edited = original.replace(b"= 1", b"= 2")
        assert len(edited) == stat.st_size
        path.write_bytes(edited)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(RuntimeError, match="Wrapper source differs"):
        load_model_class(f"{first / 'model.py'}:Custom", expected_sha256=old_hash)

    models = [load_model_class(f"{root / 'model.py'}:Custom")() for root in folders]
    for model, expected in ((models[0], (2, 2, 2, 2)), (models[1], (3, 7, 7, 9)),
                            (models[0], (2, 2, 2, 2)), (models[1], (3, 7, 7, 9))):
        prediction = model.predict(None, None)
        assert isinstance(model, Model) and isinstance(prediction, Predictions)
        assert prediction.logits == expected


@pytest.mark.parametrize("command", [["prepare"], ["run", "--methods", "gcn", "--output", "test",
                                                 "--experiment", "subset"]])
def test_exclude_datasets(monkeypatch, command):
    selections = []
    monkeypatch.setattr(cli, "_execute", lambda args: selections.append(args.datasets))
    cli.main([*command, "--exclude-datasets", "deezer"])
    assert len(selections[0]) == 50 and "deezer" not in selections[0]
    cli.main([*command, "--datasets", "texas", "cora", "deezer", "--exclude-datasets", "deezer"])
    assert selections[1] == ["texas", "cora"]
    for names in [["typo"], ["cora"], ["deezer"]]:
        args = ["--datasets", "cora", "--exclude-datasets", *names]
        with pytest.raises(SystemExit) as failure:
            cli.main([*command, *args])
        assert failure.value.code == 2
    assert len(selections) == 2


def test_script_excludes_datasets(tmp_path, bash_recipe):
    script = Path(__file__).resolve().parents[1] / "scripts/run_baseline.sh"
    args = ["--method", "gcn", "--output", tmp_path / "example", "--exclude-datasets"]
    result, calls = bash_recipe(script, *args, "deezer")
    assert result.returncode == 0
    datasets = calls[0]["options"]["--datasets"]
    assert len(datasets) == 50 and "deezer" not in datasets
    for name in ("typo", "cora"):
        result, calls = bash_recipe(script, *args, name, "--datasets", "cora")
        assert result.returncode == 2 and not calls


def test_execution_fingerprint_ignores_presentation_only(monkeypatch, tmp_path):
    monkeypatch.setattr(execution, "PACKAGE_ROOT", tmp_path)
    for name in ("reference/protocol.json", "benchmarks/locks/v1.json", "runtime/runner.py",
                 "models/model.py", "reporting/style.py", "report.py", "cli.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
    initial = execution.source_fingerprint()
    for name in ("cli.py", "report.py", "reporting/style.py"):
        (tmp_path / name).write_text("changed")
    assert execution.source_fingerprint() == initial
    for name in ("reference/protocol.json", "benchmarks/locks/v1.json", "models/model.py",
                 "runtime/runner.py"):
        (tmp_path / name).write_text("changed")
        assert execution.source_fingerprint() != initial
        (tmp_path / name).write_text("original")


def test_checkpoint_export_and_resume(tmp_path, custom_model, recorded_worker, monkeypatch):
    output = tmp_path / "run"
    args = [*run_arguments(custom_model, output), "--mode", "full"]
    exports = []
    export = execution._export

    def record(cells, directory):
        exports.append(len(list(cells.glob("*/cell.json"))))
        export(cells, directory)

    monkeypatch.setattr(execution, "_export", record)
    cli.main(args)
    assert exports == [0, 1, 2, 4, 5]
    assert len(load_package(output, require_complete=True).results) == 5
    cli.main(args)
    assert len(recorded_worker.calls) == 5


def test_resume_checks_cells_after_last_export(tmp_path, custom_model, recorded_worker, monkeypatch):
    output = tmp_path / "run"
    args = [*run_arguments(custom_model, output), "--mode", "full"]
    worker = execution.subprocess.run

    def interrupt(command, **kwargs):
        if len(recorded_worker.calls) == 3:
            raise KeyboardInterrupt
        return worker(command, **kwargs)

    monkeypatch.setattr(execution.subprocess, "run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.main(args)
    assert len(load_package(output).results) == 2
    cell = recorded_worker.calls[-1].parent / "cell.json"
    original = cell.read_bytes()
    cell.write_bytes(original + b" ")
    monkeypatch.setattr(execution.subprocess, "run", worker)
    with pytest.raises(SystemExit):
        cli.main(args)
    cell.write_bytes(original)
    cli.main(args)
    assert len(recorded_worker.calls) == 5
    assert len(load_package(output, require_complete=True).results) == 5
