"""Dataset loading preserves released partitions and verifies graph identity."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def local_dataset(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    Data = pytest.importorskip("torch_geometric.data").Data

    from nodeground.data import dataset_identity, load
    from nodeground.data.backends import graph as backend
    from nodeground.data.preprocessing import preprocess_pyg_graph

    features = np.arange(42, dtype=np.float32).reshape(14, 3)
    labels = np.array([9] * 4 + [19] * 4 + [29] * 4 + [-1, -1])
    edges = np.array([[0, 0], [1, 2], [1, 2], [2, 3], [4, 5], [8, 9]])
    source = tmp_path / "graph.npz"
    np.savez(source, features=features, target=labels, edges=edges)
    assignment = np.array([1, 1, 2, 3] * 3 + [0, 0], dtype=np.uint8)
    artifact = tmp_path / "split.npz"

    def write_split(values):
        np.savez(
            artifact, schema_version="nodeground.split-artifact.v1", benchmark="v1",
            label_regime="high-label", dataset="fixture", ratio_tag="tr0.50_va0.25_te0.25",
            num_nodes=14, idx000=values, idx000_seed=7,
        )

    write_split(assignment)
    registry = SimpleNamespace(
        data_sources={"local_raw": {"fixture": {"npz": "graph.npz"}}},
        get_dataset_entry=lambda _: {
            "loader": "local_raw", "graph_type": "graph", "source": "local", "storage": "local",
        },
    )
    monkeypatch.setattr(load, "get_node_cls_dataset_registry", lambda: registry)
    monkeypatch.setattr(load, "resolve_dataset_dir", lambda **_: str(tmp_path))
    monkeypatch.setattr(backend, "resolve_curated_dataset_dir", lambda *_, **__: tmp_path)
    canonical = preprocess_pyg_graph(
        Data(x=torch.from_numpy(features), y=torch.tensor([0] * 4 + [1] * 4 + [2] * 4 + [-1, -1]),
             edge_index=torch.from_numpy(edges.T).long()),
        add_self_loop=True, to_bidirected=True,
    )
    lock = {"datasets": {"fixture": {"graph": dataset_identity.graph_fingerprint(canonical)}}}
    monkeypatch.setattr(dataset_identity, "_benchmark_lock", lambda _: lock)

    def read():
        return load.load_dataset(
            "fixture", seed=7, feature_adapter_mode="fixed_rp", feature_adapter_dim=2,
            split_artifact_path=artifact,
            split_artifact_context={"benchmark": "v1", "label_regime": "high-label"},
        )

    return SimpleNamespace(read=read, assignment=assignment, write_split=write_split,
                           source=source, features=features, labels=labels, edges=edges)


def test_loading_preserves_fixed_masks_and_preprocesses_graph(local_dataset):
    import torch

    result = local_dataset.read()
    assert result.y.tolist() == [0] * 4 + [1] * 4 + [2] * 4 + [-1, -1]
    assert result.x.shape == (14, 2) and bool(torch.isfinite(result.x).all())
    assert result.split_source == "benchmark-artifact" and result.split_seed == 7
    masks = result.train_mask, result.val_mask, result.test_mask
    for mask, value in zip(masks, (1, 2, 3), strict=True):
        np.testing.assert_array_equal(mask.numpy(), local_dataset.assignment == value)
    assert not bool((masks[0] | masks[1] | masks[2])[-2:].any())
    edges = set(map(tuple, result.edge_index.T.tolist()))
    assert len(edges) == result.edge_index.shape[1]
    assert all((target, source) in edges for source, target in edges)
    assert all((node, node) in edges for node in range(14))


def test_split_cannot_assign_an_unlabeled_node(local_dataset):
    assignment = local_dataset.assignment.copy()
    assignment[-1] = 1
    local_dataset.write_split(assignment)
    with pytest.raises(ValueError, match="incompatible with the current labels"):
        local_dataset.read()


def test_changed_graph_content_is_rejected(local_dataset):
    features = local_dataset.features.copy()
    features[0, 0] += 1
    np.savez(local_dataset.source, features=features, target=local_dataset.labels,
             edges=local_dataset.edges)
    with pytest.raises(ValueError, match="differs from the released"):
        local_dataset.read()


def test_preparation_reuses_provider_cache_and_strict_loading_never_downloads(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    Data = pytest.importorskip("torch_geometric.data").Data

    from nodeground.data import load
    from nodeground.data.backends import graph as backend

    graph = Data(
        x=torch.arange(12, dtype=torch.float32).reshape(4, 3),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
        y=torch.tensor([0, 0, 1, 1]),
    )
    processed = tmp_path / "processed.pt"
    raw = tmp_path / "raw.json"
    downloads = []

    class CityNetwork:
        def __init__(self, root, name):
            self.processed_paths = [str(processed)]
            if not raw.is_file():
                self.download()
            if not processed.is_file():
                self.process()
            self.graph = torch.load(processed, weights_only=False)

        def download(self):
            downloads.append("download")
            torch.save(graph, processed)

        def process(self):
            torch.save(graph, processed)

        def __getitem__(self, index):
            return self.graph

    registry = SimpleNamespace(
        data_sources={"pyg": {"fixture": {"class": "CityNetwork", "name": "fixture"}}},
        get_dataset_entry=lambda _: {
            "loader": "pyg", "graph_type": "graph", "source": "pyg", "storage": "local",
        },
    )
    monkeypatch.setattr(load, "get_node_cls_dataset_registry", lambda: registry)
    monkeypatch.setattr(load, "resolve_dataset_dir", lambda **_: str(tmp_path))
    monkeypatch.setattr(backend.pyg_datasets, "CityNetwork", CityNetwork)

    assert load.prepare_dataset("fixture") is None
    cached = load._load_base_dataset("fixture", registry=registry, local_files_only=True)
    load.prepare_dataset("fixture")
    assert downloads == ["download"]
    assert torch.equal(cached.x, graph.x)
    assert torch.equal(cached.y, graph.y)
    assert torch.equal(cached.edge_index, graph.edge_index)

    processed.unlink()
    with pytest.raises(FileNotFoundError, match="Prepared dataset cache is missing"):
        load._load_base_dataset("fixture", registry=registry, local_files_only=True)
    raw.touch()
    with pytest.raises(FileNotFoundError, match="Prepared dataset cache is missing"):
        load._load_base_dataset("fixture", registry=registry, local_files_only=True)
    assert downloads == ["download"]
