"""Cache paths and split integrity checks for full and selected loads."""
import json

import numpy as np
import pytest

from nodeground import paths
from nodeground.data import split_artifacts as splits
from nodeground.integrity import sha256


def test_cache_root_prefers_explicit_then_current_then_previous(monkeypatch, tmp_path):
    monkeypatch.delenv("NODEGROUND_CACHE_DIR", raising=False)
    monkeypatch.setattr(paths.Path, "home", lambda: tmp_path)
    current = tmp_path / ".cache/nodeground"
    previous = tmp_path / ".cache/nodeground-public"
    assert paths._cache_root() == current
    previous.mkdir(parents=True)
    assert paths._cache_root() == previous
    current.mkdir()
    assert paths._cache_root() == current
    monkeypatch.setenv("NODEGROUND_CACHE_DIR", str(tmp_path))
    assert paths._cache_root() == tmp_path


def test_selected_split_checks_only_requested_file_and_detects_changes(tmp_path):
    root = tmp_path / "release"
    folder = root / "artifacts/high-label"
    folder.mkdir(parents=True)
    definition = {"datasets": ["cora", "texas"], "label_regimes": ["high-label"], "indices": [0]}
    source = {}
    for name, value in (("benchmark_definition", definition), ("benchmark_lock", {})):
        path = root / name
        path.write_text(json.dumps(value))
        source[name] = {"path": name, "source_path": name, "sha256": sha256(path)}
    files = []
    for dataset in definition["datasets"]:
        path = folder / f"{dataset}.npz"
        record = dict(dataset=dataset, label_regime="high-label", ratio_tag="test", num_nodes=1)
        np.savez(path, **record, schema_version=splits.SPLIT_ARTIFACT_SCHEMA_VERSION,
                 benchmark="v1", idx000=[1], idx000_seed=1)
        files.append(dict(record, path=path.relative_to(root).as_posix(), sha256=sha256(path),
                          size_bytes=path.stat().st_size, split_indices=[0]))
    counts = dict(datasets=2, label_regimes=1, artifacts=2, splits=2,
                  total_bytes=sum(item["size_bytes"] for item in files))
    manifest = dict(schema_version=splits.SPLIT_RELEASE_SCHEMA_VERSION, benchmark="v1",
                    release_id="test", source=source, files=files, counts=counts)
    (root / "manifest.json").write_text(json.dumps(manifest))
    options = dict(benchmark="v1", release_id="test", repo_root=root)
    splits.verify_benchmark_split_release(root, **options)
    (folder / "texas.npz").unlink()
    splits.verify_benchmark_split_release(root, **options, dataset="cora", label_regime="high-label")
    with pytest.raises(splits.SplitReleaseError, match="texas.npz"):
        splits.verify_benchmark_split_release(root, **options)
    with pytest.raises(splits.SplitReleaseError, match="Unknown split dataset"):
        splits.verify_benchmark_split_release(root, **options, dataset="missing")
    path = folder / "cora.npz"
    path.write_bytes(b"x" + path.read_bytes()[1:])
    with pytest.raises(splits.SplitReleaseError, match="cora.npz"):
        splits.verify_benchmark_split_release(root, **options, dataset="cora")
