"""TAG inputs must match their pinned bytes before any file is parsed."""

import hashlib
import pickle
import re
from pathlib import Path

import pytest

from nodeground.data import dataset_artifacts as artifacts
from nodeground.data.catalog import NodeClsDatasetRegistry, tag_file_lock


def test_tag_lock_covers_exactly_the_catalog():
    lock = tag_file_lock()
    assert re.fullmatch("[0-9a-f]{40}", lock["revision"])
    entries = NodeClsDatasetRegistry().data_sources["hf_tag"]
    assert len(entries) == 11
    expected = set()
    for config in entries.values():
        assert (config["hf_repo"], config["hf_revision"]) == (lock["repo_id"], lock["revision"])
        graph_key = "csv_file" if config["format"] == "csv_neighbors" else "processed_file"
        for key in (graph_key, "feature_file"):
            expected.add(f"{config['hf_subdir']}/{config[key]}")
    assert len(expected) == 22
    assert lock["files"].keys() == expected
    for record in lock["files"].values():
        assert record["size_bytes"] > 0
        assert re.fullmatch("[0-9a-f]{64}", record["sha256"])


def _record(data):
    return {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class _UnsupportedMetadata:
    pass


def test_tag_cache_repair_and_download_verification(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    name = "cora/processed_data.pt"
    files = {name: _record(b"good")}
    monkeypatch.setattr(artifacts, "tag_file_lock", lambda: {**tag_file_lock(), "files": files})
    path = tmp_path / name
    path.parent.mkdir()
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path.write_bytes(b"bad!" if len(calls) == 1 else b"good")
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    with pytest.raises(artifacts.DatasetArtifactError, match="Unpinned"):
        with artifacts.open_tag_file(tmp_path, "unlisted.pt"):
            pytest.fail("Unexpected file accepted")
    with pytest.raises(artifacts.DatasetArtifactError, match="corrupt"):
        with artifacts.open_tag_file(tmp_path, name):
            pytest.fail("Wrong download accepted")
    with artifacts.open_tag_file(tmp_path, name) as handle:
        assert handle.read() == b"good"
    assert calls[-1]["force_download"] is True
    assert calls[-1]["revision"] == tag_file_lock()["revision"]
    assert calls[-1]["repo_id"] == tag_file_lock()["repo_id"]
    with artifacts.open_tag_file(tmp_path, name) as handle:
        assert handle.read() == b"good"
    assert len(calls) == 2


@pytest.mark.parametrize("name", ["tag_cora", "tag_texas"])
def test_tag_loader_checks_both_inputs_before_restricted_load(tmp_path, monkeypatch, name):
    torch = pytest.importorskip("torch")
    Data = pytest.importorskip("torch_geometric.data").Data
    from nodeground.data.backends.graph import load_hf_tag_dataset_as_pyg

    registry = NodeClsDatasetRegistry()
    config = registry.data_sources["hf_tag"][name]
    folder = tmp_path / config["hf_subdir"]
    folder.mkdir()
    features = folder / config["feature_file"]
    x = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    # Each class needs two nodes to survive v1 label preprocessing.
    expected_x = x[[0, 2, 3, 4]]
    expected_y = [0, 1, 1, 0]
    if "csv_file" in config:
        graph = folder / config["csv_file"]
        graph.write_text("node_id,label,neighbor_ids\n2,1,[0]\n0,0,[2]\n4,0,[]\n3,1,[]\n")
        torch.save(x, features)
    else:
        graph = folder / config["processed_file"]
        torch.save(Data(edge_index=torch.tensor([[0, 1], [1, 0]]), y=torch.tensor(expected_y)), graph)
        torch.save(expected_x, features)

    files = {p.relative_to(tmp_path).as_posix(): _record(p.read_bytes()) for p in (graph, features)}
    monkeypatch.setattr(artifacts, "tag_file_lock", lambda: {"files": files})
    original = torch.load
    calls = []

    def restricted_load(handle, **kwargs):
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        calls.append(Path(handle.name))
        return original(handle, **kwargs)

    def read():
        return load_hf_tag_dataset_as_pyg(
            data_name=name, registry=registry, dataset_dir=str(tmp_path), local_files_only=True,
        )

    monkeypatch.setattr(torch, "load", restricted_load)
    before = set(torch.serialization.get_safe_globals())
    for path in (graph, features):
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with pytest.raises(artifacts.DatasetArtifactError, match="corrupt"):
            read()
        assert not calls
        path.write_bytes(raw)

    result = read()
    assert set(torch.serialization.get_safe_globals()) == before
    assert calls == ([features] if "csv_file" in config else [features, graph])
    assert torch.equal(result.x, expected_x)
    assert result.y.tolist() == expected_y
    assert result.edge_index.tolist() == [[0, 1], [1, 0]]

    if "processed_file" in config:
        # Even a file matching the manifest must not trigger an unrestricted retry.
        result.extra = _UnsupportedMetadata()
        torch.save(result, graph)
        files[graph.relative_to(tmp_path).as_posix()] = _record(graph.read_bytes())
        calls.clear()
        with pytest.raises(pickle.UnpicklingError):
            read()
        assert calls == [features, graph]
        assert set(torch.serialization.get_safe_globals()) == before
