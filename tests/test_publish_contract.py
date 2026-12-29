"""Publish run packages verbatim while keeping execution files local."""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from nodeground import cache
from nodeground.integrity import sha256
from nodeground.package import load_package, request_fingerprint, write_package

PARENT = "a" * 40
PUBLISHED = "b" * 40


@pytest.fixture(autouse=True)
def no_live_hub(monkeypatch):
    def forbidden():
        pytest.fail("Publication must not contact a real Hub")

    monkeypatch.setattr(cache, "_hub", forbidden)


@pytest.fixture
def run_package(tmp_path):
    request = {
        "search_budgets": {"gcn": 2},
        "scope": {"methods": ["gcn"], "datasets": ["cora"], "ratios": ["50-25-25"],
                  "indices": [0], "variants": {"gcn": ["hp_tuned"]}},
    }
    identity = {"method": "gcn", "display_name": "GCN", "family": "supervised",
                "dataset": "cora", "label_ratio": "50-25-25", "index": 0,
                "source": "native", "task_type": "multiclass", "seed": 42,
                "selection_metric": "ce_loss", "selection_mode": "min",
                "hyperparameters_json": json.dumps({"hidden_dim": 16})}
    final = {**identity, "variant": "hp_tuned", "status": "ok", "selected_trial_id": 2,
             "accuracy_test": .9, "macro_f1_test": .8, "cross_entropy_test": .2,
             "cross_entropy_validation": .5, "fit_seconds": 1., "prediction_seconds": 2.,
             "workflow_seconds": 3., "gpu_memory_applicable": False}
    trial = {**identity, "trial_id": 2, "selected": True, "accuracy_test": .7,
             "cross_entropy_validation": .4}
    metadata = {"method_settings": {"gcn": {"fixed": {"predictor_max_epochs": 3},
                                            "search_space": []}}}
    package = write_package(tmp_path / "run", [final], [trial], experiment_id="quickstart",
                            request=request, metadata=metadata)
    (package.root / "run.json").write_text(json.dumps({"request": request}))
    (package.root / "cells").mkdir()
    (package.root / "cells" / "execution.log").write_text("local execution trace\n")
    (package.root / "report").mkdir()
    (package.root / "report" / "leaderboard.csv").write_text("local report\n")
    return package


def recording_hub(monkeypatch, run_package):
    """Never instantiate an HF client; inspect staged files inside the fake commit."""
    captured = {"commits": [], "resolutions": []}

    class Api:
        def repo_info(self, repo_id, *, repo_type, revision):
            captured["resolutions"].append((repo_id, repo_type, revision))
            return SimpleNamespace(sha=PARENT)

        def create_commit(self, repo_id, **options):
            operations = options.pop("operations")
            stage = Path(operations[0].path_or_fileobj).parent
            package = load_package(stage, require_complete=True,
                                   expected_request=run_package.manifest["request"])
            captured["commits"].append({
                "repo_id": repo_id, "options": options,
                "uploads": {op.path_in_repo: Path(op.path_or_fileobj).read_bytes()
                            for op in operations},
                "stage": stage, "package": package,
            })
            return SimpleNamespace(oid=PUBLISHED, commit_url="https://example.invalid/commit")

    hub = SimpleNamespace(HfApi=Api,
                          CommitOperationAdd=lambda **values: SimpleNamespace(**values))
    monkeypatch.setattr(cache, "_hub", lambda: hub)
    return captured


def test_publish_uploads_only_verbatim_standard_package_files(run_package, monkeypatch):
    before = {p.relative_to(run_package.root): p.read_bytes()
              for p in run_package.root.rglob("*") if p.is_file()}
    captured = recording_hub(monkeypatch, run_package)
    receipt = cache.publish_package(run_package.root, repo_id="example/node-results",
                                    path="experiments/quickstart", revision="shared-results/v1",
                                    parent_commit=PARENT, message="Publish verified run")

    assert captured["resolutions"] == [("example/node-results", "dataset", "shared-results/v1")]
    assert len(captured["commits"]) == 1
    commit = captured["commits"][0]
    assert commit["repo_id"] == "example/node-results"
    assert commit["options"] == {"repo_type": "dataset", "revision": "shared-results/v1",
                                  "commit_message": "Publish verified run", "parent_commit": PARENT}
    assert commit["uploads"] == {
        f"experiments/quickstart/{name}": before[Path(name)] for name in ("manifest.json", "results.parquet", "trials.parquet")
    }
    assert commit["stage"] != run_package.root and not commit["stage"].exists()
    staged = commit["package"]
    assert staged.manifest == run_package.manifest
    assert staged.manifest["request_sha256"] == request_fingerprint(staged.manifest["request"])
    pd.testing.assert_frame_equal(staged.results, run_package.results)
    pd.testing.assert_frame_equal(staged.trials, run_package.trials)
    final, trial = staged.results.iloc[0], staged.trials.iloc[0]
    assert final.selected_trial_id == trial.trial_id == 2 and trial.selected
    assert final.accuracy_test == .9 and trial.accuracy_test == .7
    assert final.cross_entropy_validation == .5 and trial.cross_entropy_validation == .4
    assert receipt["request_sha256"] == run_package.manifest["request_sha256"]
    assert receipt["commit_sha"] == receipt["revision"] == PUBLISHED
    assert receipt["parent_commit"] == PARENT
    assert {p.relative_to(run_package.root): p.read_bytes()
            for p in run_package.root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("damage,error,match", [
    ("bytes", cache.PackageIntegrityError, "checksum or size mismatch"),
    ("partial", cache.PackageIncompleteError, "partial"),
    ("forged-complete", cache.PackageIntegrityError, "missing requested result cells"),
    ("request", cache.PackageIntegrityError, "request fingerprint mismatch"),
    ("trial-link", cache.PackageIntegrityError, "Selected trial link"),
])
def test_publish_rejects_invalid_run_before_loading_hub(run_package, damage, error, match):
    root = run_package.root
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if damage == "bytes":
        with (root / "results.parquet").open("ab") as stream:
            stream.write(b"damaged after execution")
    elif damage in {"partial", "forged-complete"}:
        manifest["request"]["scope"]["indices"] = [0, 1]
        manifest["request_sha256"] = request_fingerprint(manifest["request"])
        if damage == "partial":
            manifest["status"] = "partial"
    elif damage == "request":
        manifest["request"]["search_budgets"]["gcn"] = 3
    elif damage == "trial-link":
        # Recompute checksums so this exercises semantic validation, not byte corruption.
        results_path = root / "results.parquet"
        frame = pd.read_parquet(results_path)
        frame.loc[:, "selected_trial_id"] = pd.array([999], dtype="Int64")
        frame.to_parquet(results_path, index=False)
        manifest["files"]["results.parquet"].update(
            sha256=sha256(results_path), size_bytes=results_path.stat().st_size)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(error, match=match):
        cache.publish_package(root, repo_id="example/node-results", path="experiments/quickstart")
    # The autouse forbidden _hub proves rejection precedes any remote lookup or mutation.


def test_publish_revalidates_staged_bytes_before_commit(run_package, monkeypatch):
    captured = recording_hub(monkeypatch, run_package)
    original_copy = cache.shutil.copyfile

    def corrupt_staged_results(source, destination):
        result = original_copy(source, destination)
        if Path(destination).name == "results.parquet":
            with Path(destination).open("ab") as stream:
                stream.write(b"staging corruption")
        return result

    monkeypatch.setattr(cache.shutil, "copyfile", corrupt_staged_results)
    with pytest.raises(cache.PackageIntegrityError, match="checksum or size mismatch"):
        cache.publish_package(run_package.root, repo_id="example/node-results",
                              path="experiments/quickstart")
    assert captured["commits"] == []
    assert len(captured["resolutions"]) == 1
    load_package(run_package.root, require_complete=True)
