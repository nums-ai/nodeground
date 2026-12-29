"""The Deezer graph must be supplied locally and match the historical bytes."""

import hashlib

import pytest

from nodeground.data import dataset_artifacts as artifacts
from nodeground.data.catalog import NodeClsDatasetRegistry


def test_deezer_requires_local_file(monkeypatch, tmp_path):
    monkeypatch.delenv("NODEGROUND_DEEZER_NPZ", raising=False)
    with pytest.raises(artifacts.DatasetArtifactError, match="Set NODEGROUND_DEEZER_NPZ"):
        artifacts.open_deezer_file()
    monkeypatch.setenv("NODEGROUND_DEEZER_NPZ", str(tmp_path / "missing.npz"))
    with pytest.raises(artifacts.DatasetArtifactError, match=artifacts.DEEZER_FILE["sha256"]):
        artifacts.open_deezer_file()


def test_deezer_verifies_each_load(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch_geometric")
    from nodeground.data.backends.graph import load_local_raw_dataset_as_pyg

    path = tmp_path / "deezer_europe.npz"
    np.savez(path, edges=[[0, 1]], target=[1, 0] * 5, features=[[1, 2], [3, 4]] * 5)
    content = path.read_bytes()
    monkeypatch.setattr(artifacts, "DEEZER_FILE", {
        "size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
    })
    monkeypatch.setenv("NODEGROUND_DEEZER_NPZ", str(path))
    registry = NodeClsDatasetRegistry()
    data = load_local_raw_dataset_as_pyg("deezer", registry, "", local_files_only=True)
    assert data.x.tolist() == [[1, 2], [3, 4]] * 5
    assert data.y.flatten().tolist() == [1, 0] * 5
    path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    with pytest.raises(artifacts.DatasetArtifactError, match="SHA-256"):
        load_local_raw_dataset_as_pyg("deezer", registry, "")
