"""Common model inputs, prediction validation and evaluation boundaries."""

import json
from math import isnan
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def model_args(tmp_path, tiny_graph):
    import torch

    return SimpleNamespace(
        dataset="cora", method="custom", model_entrypoint="model.py:Custom",
        results_dir=str(tmp_path), device=torch.device("cpu"), index=0, seed=123,
        label_ratio="10-10-80", train_ratio=0.1, val_ratio=0.1, test_ratio=0.8,
    )


def run_model(args, model, graph, monkeypatch, *, measurements=None):
    from nodeground.data import load
    from nodeground.runtime.runner import run_node_classification_benchmark

    monkeypatch.setattr(load, "load_dataset", lambda *a, **kw: graph.clone())
    return run_node_classification_benchmark(
        args, model_factory=model,
        identity={"method": "custom", "family": "supervised", "variants": ["default"]},
        measurements=measurements,
    )


def test_model_receives_visible_labels_and_final_scoring_uses_original_targets(
    model_args, tiny_graph, monkeypatch,
):
    import torch

    from nodeground.models import FitReport, Model, ModelContext, ModelData, Predictions
    from nodeground.runtime import runner
    from nodeground.runtime.resources import ResourceMetrics

    tiny_graph.y = torch.tensor([0, 1, 0, 1, 2, 2])
    logits = torch.eye(3)[tiny_graph.y]
    phase = {"name": None}
    phases = iter(("fit", "predict"))

    class Custom(Model):
        def fit(self, data, context):
            assert phase["name"] == "fit"
            assert isinstance(data, ModelData) and isinstance(context, ModelContext)
            assert data.num_classes == context.num_classes == 3
            assert context.task_type == "multiclass"
            assert data.graph.y.tolist() == [0, 1, 0, 1, -1, -1]
            assert not hasattr(context, "test_labels")
            assert context.evaluate(logits=logits)["metrics"]["acc"] == {"val": 1.0}
            with pytest.raises(ValueError, match="partition"):
                context.evaluate(logits=logits, partition="test")
            data.graph.y.fill_(-1)
            data.graph.test_mask.fill_(False)
            return FitReport(
                trials=[{"trial_id": 1, "status": "ok", "hparams": {"width": 3}}],
                selected_trial_id=1,
            )

        def predict(self, data, context):
            assert phase["name"] == "predict" and not torch.is_grad_enabled()
            return Predictions(logits=logits)

    def measure(call, **kwargs):
        name = phase["name"] = next(phases)
        result = call()
        phase["name"] = None
        return result, ResourceMetrics(wall_time_sec=12.0 if name == "fit" else 3.0)

    monkeypatch.setattr(runner, "measure_execution", measure)
    root = run_model(model_args, Custom, tiny_graph, monkeypatch)
    selected = json.loads((root / "results.json").read_text())["hp_tuned"]["selected"]
    assert selected["metrics"]["acc"]["test"] == 1.0
    assert selected["hparams"] == {"width": 3}
    assert (selected["fit_seconds"], selected["prediction_seconds"],
            selected["workflow_seconds"]) == (12.0, 3.0, 15.0)
    assert tiny_graph.y.tolist() == [0, 1, 0, 1, 2, 2]
    assert bool(tiny_graph.test_mask.any())


@pytest.mark.parametrize("invalid", ["shape", "nonfinite"])
def test_invalid_predictions_are_rejected(model_args, tiny_graph, monkeypatch, invalid):
    import torch

    from nodeground.models import Model, Predictions

    class Custom(Model):
        def predict(self, data, context):
            logits = (torch.ones((6, 1)) if invalid == "shape"
                      else torch.full((6, 2), float("nan")))
            return Predictions(logits=logits)

    with pytest.raises(ValueError, match="finite logits with shape"):
        run_model(model_args, Custom, tiny_graph, monkeypatch)
    assert not (Path(model_args.results_dir) / "results.json").exists()


def test_prediction_failure_preserves_completed_fit(model_args, tiny_graph, monkeypatch):
    from nodeground.models import Model
    from nodeground.runtime import runner
    from nodeground.runtime.resources import ResourceMetrics
    from nodeground.runtime.types import RunMeasurements

    class Custom(Model):
        def predict(self, data, context):
            raise RuntimeError("prediction failed")

    def measure(call, **kwargs):
        return call(), ResourceMetrics(wall_time_sec=1.0)

    monkeypatch.setattr(runner, "measure_execution", measure)
    measurements = RunMeasurements()
    with pytest.raises(RuntimeError, match="prediction failed"):
        run_model(model_args, Custom, tiny_graph, monkeypatch, measurements=measurements)
    fit = json.loads((Path(model_args.results_dir) / "fit-summary.json").read_text())
    assert fit["hp_tuned"]["selected"]["prediction_seconds"] is None
    assert measurements.fit_resource.wall_time_sec == 1.0
    assert measurements.prediction_resource is None


def test_registered_model_trains_and_predicts_through_common_interface(tmp_path, tiny_graph):
    import torch

    from nodeground.data.spec import DatasetSpec
    from nodeground.models import FitReport, ModelContext, Predictions
    from nodeground.models.registry import build_method_from_args
    from nodeground.runtime.hparam_search import SearchDimension
    from nodeground.runtime.model_data import ModelInput

    tiny_graph.y = torch.tensor([0, 1, 0, 1, 2, 2])
    args = SimpleNamespace(
        method="mlp", dataset="cora", device=torch.device("cpu"),
        index=0, seed=17, experiment_index=None, hp_search_budget=2,
        train_ratio=.5, val_ratio=.25, test_ratio=.25,
        predictor_max_epochs=1, predictor_patience=1, hidden_dim=8, num_layers=1,
    )
    method = build_method_from_args(args)
    args.hp_search_space = (SearchDimension("hidden_dim", kind="choice", values=(4,)),)
    prepared = ModelInput(lambda: tiny_graph.clone())
    context = ModelContext(
        args, tmp_path, args.device, DatasetSpec("cora", "graph"),
        prepared.data, prepared.evaluate,
    )
    report = method.fit(prepared.data, context)
    output = method.predict(prepared.data, context)
    assert isinstance(report, FitReport) and isinstance(output, Predictions)
    assert output.logits.shape == (6, 3) and bool(torch.isfinite(output.logits).all())
    assert bool((prepared.data.graph.y[tiny_graph.test_mask] == -1).all())
    visible = context.evaluate(output.predictions, logits=output.logits)
    assert all(set(values) == {"val"} for values in visible["metrics"].values())
    recorded = prepared.evaluate(output.predictions, logits=output.logits)
    assert len(report.trials) == 2
    selected = next(trial for trial in report.trials if trial["trial_id"] == report.selected_trial_id)
    assert selected["status"] == "ok" and selected["metrics"] == recorded["metrics"]


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("index,seeds", [
    (0, (2087640185, 1187575569, 1037509016, 717739038)),
    (1, (775292318, 1127752763, 257610833, 1272109419)),
])
def test_common_seed_domains_control_preparation_and_shared_training(
    tmp_path, tiny_graph, monkeypatch, custom, index, seeds,
):
    import torch

    from nodeground.data import load, split_artifacts
    from nodeground.models import Predictions
    from nodeground.models import registry
    from nodeground.models.settings import MethodSettings
    from nodeground.runtime import cell_worker
    from nodeground.runtime.hparam_search import SearchDimension, clone_args_with_overrides
    from nodeground.training.node_classification import NodeClassificationMethod

    global_seed, train_seed, search_seed, trial_seed = seeds
    phases = []
    method_name = "seeded" if custom else "mlp"

    def logits(width):
        return torch.eye(2)[torch.arange(6) % 2] * (4 if width == 4 else 0)

    class Shared(NodeClassificationMethod):
        settings = MethodSettings({"hidden_dim": 8}, (
            SearchDimension("hidden_dim", kind="choice", values=(4,)),
        ))

        def __init__(self, hidden_dim=8):
            assert torch.initial_seed() == global_seed
            phases.append("construct")
            self.method_name = method_name
            super().__init__(hidden_dim=hidden_dim)

        def _fit_once(self, *, args, task_type, **kwargs):
            assert args.seed == global_seed
            assert args.hp_search_seed == search_seed
            assert args.local_files_only is True
            assert torch.initial_seed() == (train_seed if args.hidden_dim == 8 else trial_seed)
            phases.append(f"fit:{args.hidden_dim}")
            return {"metrics": self._context._evaluate_candidate(
                logits=logits(args.hidden_dim), task_type=task_type,
            )}

        def predict(self, data, context):
            return Predictions(logits=logits(self._fit_state["selected_predictor_args"].hidden_dim))

    def build(args):
        method = Shared()
        method.args = args
        method.settings.apply(args)
        return method

    def prepare(*args, **kwargs):
        assert torch.initial_seed() == global_seed
        phases.append("prepare")
        return tiny_graph.clone()

    def load_class(*args, **kwargs):
        assert torch.initial_seed() == global_seed
        phases.append("import")
        return Shared

    def prepare_assets(data_name):
        assert data_name == "cora"
        phases.append("assets")
        torch.manual_seed(999)

    split = tmp_path / "split.json"
    split.write_text("{}")
    monkeypatch.setattr(load, "build_load_dataset_kwargs_from_args",
                        lambda *a, **kw: {"split_artifact_path": split})
    monkeypatch.setattr(load, "load_dataset", prepare)
    monkeypatch.setattr(registry, "build_method_from_args", build)
    monkeypatch.setattr(cell_worker, "source_fingerprint", lambda: {})
    monkeypatch.setattr(cell_worker, "verify_model_source", lambda options: None)
    monkeypatch.setattr(cell_worker, "load_model_class", load_class)
    monkeypatch.setattr(load, "prepare_dataset", prepare_assets)
    monkeypatch.setattr(split_artifacts, "ensure_benchmark_split_release", lambda *a, **kw: None)
    options = {
        "source": {}, "experiment": "example", "method": method_name, "dataset": "cora",
        "label_ratio": "50-25-25", "index": index, "device": "cpu", "search_budget": 2,
        "config": {},
    }
    if custom:
        options.update(
            model={"method": method_name, "display_name": "Seeded", "family": "supervised",
                   "source": "user", "variants": ["default", "hp_tuned"]},
            wrapper="model.py:Shared", wrapper_sha256="source-hash",
            wrapper_source={"root": ".", "files": {}, "sha256": "source-hash"},
        )
    payload = cell_worker.evaluate(options, tmp_path / "cell")
    assert phases == (["import", "assets", "prepare", "construct"] if custom
                      else ["construct", "assets", "prepare"]) + [
        "fit:8", "fit:4",
    ]
    journal = json.loads((tmp_path / "cell" / "trial-observations.json").read_text())
    assert [trial["seed"] for trial in journal] == [train_seed, trial_seed]
    for row in payload["results"]:
        assert row["seed"] == global_seed
        assert row["gpu_memory_applicable"] is False
    for key in ("train_seed", "hp_search_seed"):
        with pytest.raises(ValueError, match="execution settings"):
            clone_args_with_overrides(SimpleNamespace(), {key: 0})


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("candidate_error", [None, "selection", "import", "io", "oom"])
def test_shared_search_preserves_distinct_candidate_parameters_in_saved_results(
    model_args, tiny_graph, monkeypatch, tmp_path, custom, candidate_error,
):
    import torch

    from nodeground.data import load
    from nodeground.models import Predictions
    from nodeground.package import load_package, write_package
    from nodeground.runtime.hparam_search import SearchDimension
    from nodeground.runtime.runner import run_node_classification_benchmark
    from nodeground.runtime.serialization import flatten_summary
    from nodeground.training.node_classification import NodeClassificationMethod

    model_args.method = "shared" if custom else "mlp"
    model_args.hidden_dim = "8"
    model_args.hp_search_budget = 2
    model_args.hp_search_space = (SearchDimension("hidden_dim", kind="choice", values=(4,)),)
    if not custom:
        del model_args.model_entrypoint

    def logits(width):
        return torch.eye(2)[torch.arange(6) % 2] * (4 if width == 4 else 0)

    class Shared(NodeClassificationMethod):
        method_name = model_args.method

        def _fit_once(self, *, args, task_type, **kwargs):
            args.hidden_dim = int(args.hidden_dim)
            if args.hidden_dim == 4 and candidate_error in {"import", "io", "oom"}:
                error = {"import": ImportError, "io": FileNotFoundError,
                         "oom": torch.OutOfMemoryError}[candidate_error]
                raise error("candidate failed")
            return {
                "metrics": self._context._evaluate_candidate(
                    logits=logits(args.hidden_dim), task_type=task_type,
                ),
                "train_resource": {"wall_time_sec": 3.0},
                "validation_resource": {"wall_time_sec": 1.0},
                "inference_resource": {"wall_time_sec": 2.0},
            }

        def selection_key(self, metric_payload):
            if candidate_error == "selection":
                raise ValueError("candidate selection failed")
            return super().selection_key(metric_payload)

        def predict(self, data, context):
            return Predictions(logits=logits(self._fit_state["selected_predictor_args"].hidden_dim))

    monkeypatch.setattr(load, "load_dataset", lambda *a, **kw: tiny_graph.clone())
    if candidate_error in {"import", "io"}:
        error = ImportError if candidate_error == "import" else FileNotFoundError
        with pytest.raises(error, match="candidate failed"):
            run_node_classification_benchmark(model_args, method=Shared())
        journal = json.loads((Path(model_args.results_dir) / "trial-observations.json").read_text())
        assert [(trial["trial_id"], trial["status"]) for trial in journal] == [(1, "ok")]
        assert not (Path(model_args.results_dir) / "results.json").exists()
        return
    root = run_node_classification_benchmark(model_args, method=Shared())
    summary = json.loads((root / "results.json").read_text())
    skipped = candidate_error is not None
    journal = json.loads((root / "trial-observations.json").read_text())
    assert [(trial["trial_id"], trial["status"]) for trial in journal] == [
        (1, "ok"), (2, "skipped" if skipped else "ok"),
    ]
    search = summary["diagnostics"]["hp_tuned"]["search"] if custom else summary["hp_tuned"]["search"]
    assert search["completed_trials"] == 2
    assert search["successful_trials"] == (1 if skipped else 2)
    assert search["skipped_trials"] == int(skipped)
    options = {
        "method": model_args.method, "experiment": "example", "dataset": "cora",
        "label_ratio": model_args.label_ratio, "index": 0, "search_budget": 2,
    }
    if custom:
        options["model"] = {
            "method": "shared", "display_name": "Shared", "family": "supervised",
            "source": "user", "variants": ["default", "hp_tuned"],
        }
    payload = flatten_summary(summary, options, metadata={
        "seed": model_args.seed, "device_type": "cpu",
    })
    request = {"scope": {
        "methods": [model_args.method], "datasets": ["cora"],
        "ratios": [model_args.label_ratio], "indices": [0],
        "variants": {model_args.method: ["default", "hp_tuned"]},
    }}
    package_root = tmp_path / "package"
    write_package(package_root, payload["results"], payload["trials"],
                  experiment_id="example", request=request)
    package = load_package(package_root, require_complete=True)
    results = package.results.set_index("variant")
    trials = package.trials.set_index("trial_id")
    selected_id, selected_width = (1, 8) if skipped else (2, 4)
    for variant, trial_id, width in (("default", 1, 8), ("hp_tuned", selected_id, selected_width)):
        assert json.loads(results.loc[variant, "hyperparameters_json"]) == {"hidden_dim": width}
        assert json.loads(trials.loc[trial_id, "hyperparameters_json"]) == {"hidden_dim": width}
    assert results.loc["hp_tuned", "selected_trial_id"] == selected_id
    assert bool(trials.loc[selected_id, "selected"])
    assert isnan(trials.loc[2, "accuracy_validation"]) == skipped
    assert json.loads(trials.loc[2, "hyperparameters_json"]) == {"hidden_dim": 4}
    assert results.loc["default", "fit_seconds"] == 4.0
    assert results.loc["default", "prediction_seconds"] == 2.0


@pytest.mark.parametrize("selected", [True, False])
def test_model_managed_search_with_defaults_records_tuned_results(
    tmp_path, tiny_graph, monkeypatch, selected,
):
    from nodeground.data import load
    from nodeground.package import load_package, write_package
    from nodeground.runtime.cell_worker import evaluate
    from nodeground.runtime import preparation
    from nodeground.runtime.execution import source_fingerprint
    from nodeground.runtime.model_source import external_model

    shared_package = tmp_path / "nodeground"
    shared_package.mkdir()
    (shared_package / "__init__.py").write_text("raise AssertionError('NodeGround must stay shared')")
    model = tmp_path / "model.py"
    model.write_text(
        "import torch\n"
        "from nodeground.models import Model, FitReport, Predictions\n"
        "from nodeground.models.settings import MethodSettings\n"
        "class OwnSearch(Model):\n"
        "    settings = MethodSettings({'width': 8, 'selected': True})\n"
        "    method_family = 'supervised'\n"
        "    def __init__(self, width, selected):\n"
        "        assert width == 8\n"
        "        self.selected = selected\n"
        "    def fit(self, data, context):\n"
        "        assert (data.graph.y[data.graph.test_mask] == -1).all()\n"
        "        return FitReport(trials=[{'trial_id': 1, 'status': 'ok',\n"
        "                         'hparams': {'width': 8}}],\n"
        "                         selected_trial_id=1 if self.selected else None)\n"
        "    def predict(self, data, context):\n"
        "        return Predictions(logits=torch.eye(2)[torch.arange(data.graph.num_nodes) % 2])\n"
    )
    declaration = external_model(
        f"{model}:OwnSearch", method="own-search", name="Own search", family=None,
        variant="hp_tuned", search_budget=1,
    )
    split = tmp_path / "split.json"
    split.write_text("{}")
    monkeypatch.setattr(load, "build_load_dataset_kwargs_from_args",
                        lambda *a, **kw: {"split_artifact_path": split})
    monkeypatch.setattr(load, "load_dataset", lambda *a, **kw: tiny_graph.clone())
    monkeypatch.setattr(preparation, "prepare_cell_assets", lambda *a, **kw: None)
    options = {
        **declaration, "source": source_fingerprint(), "experiment": "example",
        "method": "own-search", "dataset": "cora", "label_ratio": "50-25-25",
        "index": 0, "device": "cpu", "search_budget": 1,
        "config": {"methods": {"own-search": {"selected": selected}}},
    }
    payload = evaluate(options, tmp_path / "cell")
    root = tmp_path / "package"
    request = {"scope": {
        "methods": ["own-search"], "datasets": ["cora"], "ratios": ["50-25-25"],
        "indices": [0], "variants": {"own-search": ["hp_tuned"]},
    }}
    write_package(root, payload["results"], payload["trials"],
                  experiment_id="example", request=request)
    package = load_package(root, require_complete=True)
    result = package.results.iloc[0]
    assert result.variant == "hp_tuned"
    if selected:
        assert result.status == "ok" and result.accuracy_test == 1.0
        assert result.selected_trial_id == package.trials.iloc[0].trial_id == 1
        assert bool(package.trials.iloc[0].selected)
        assert json.loads(result.hyperparameters_json) == {"width": 8}
    else:
        assert result.status == "runtime_failure"
        assert "requires a selected trial" in result.failure_reason


def test_nested_measurement_preserves_peak_with_current_cuda_device(monkeypatch):
    torch = pytest.importorskip("torch")

    from nodeground.runtime.resources import measure_execution

    memory = {"peak": 0}
    devices = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "synchronize", devices.append)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: memory.update(peak=0))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: memory["peak"])

    def inner():
        memory["peak"] = 100
        return "prediction"

    def outer():
        memory["peak"] = 600
        result, metrics = measure_execution(inner, device=torch.device("cuda:1"))
        assert metrics.gpu_peak_allocated_bytes == 100
        return result

    for device in ("cuda", torch.device("cuda"), torch.device("cuda:1")):
        result, metrics = measure_execution(outer, device=device)
        assert result == "prediction" and metrics.gpu_peak_allocated_bytes == 600
    assert set(devices) == {torch.device("cuda:1")}
