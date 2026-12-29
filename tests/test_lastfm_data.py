"""LastFM Asia uses the SNAP archive and the released CSV/JSON representation."""

import hashlib
import io
import zipfile

import pytest

from nodeground.data import dataset_artifacts as artifacts
from nodeground.data.catalog import NodeClsDatasetRegistry


def _pin(content):
    return {"size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


@pytest.fixture
def snap(monkeypatch):
    config = NodeClsDatasetRegistry().data_sources["local_raw"]["lastfm_asia"]
    files = {
        "lastfm_asia_edges.csv": b"node_1,node_2\n0,1\n2,3\n",
        "lastfm_asia_features.json": b'{"0":[0],"1":[1],"2":[0,1],"3":[]}',
        "lastfm_asia_target.csv": b"id,target\n0,0\n1,0\n2,1\n3,1\n",
    }
    assert {config[key] for key in ("edges", "features", "targets")} == files.keys()
    assert {record["path"] for record in config["source_files"]} == files.keys()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(f"lasftm_asia/{name}", content)
        archive.writestr("lasftm_asia/README.txt", "Unneeded")
        archive.writestr("../unexpected", "Untrusted")

    payload = buffer.getvalue()
    config["source_archive"].update(_pin(payload))
    for record in config["source_files"]:
        record.update(_pin(files[record["path"]]))
    calls = []

    def download(url, *, timeout):
        assert url == "https://snap.stanford.edu/data/lastfm_asia.zip"
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(artifacts, "urlopen", download)
    return config, files, calls


def test_snap_download_reuse_and_repair(tmp_path, snap):
    config, files, calls = snap
    root = tmp_path / "lastfm_asia"

    def resolve(offline=False):
        return artifacts.resolve_curated_dataset_dir(
            "lastfm_asia", config, root, local_files_only=offline,
        )

    with pytest.raises(artifacts.DatasetArtifactError, match="Missing"):
        resolve(offline=True)
    assert not calls
    assert resolve() == root
    assert {p.name: p.read_bytes() for p in root.iterdir()} == files
    assert not (tmp_path / "unexpected").exists()
    assert resolve(offline=True) == resolve() == root
    assert len(calls) == 1

    target = root / config["targets"]
    target.write_bytes(target.read_bytes().replace(b"3,1", b"3,0"))
    with pytest.raises(artifacts.DatasetArtifactError, match="corrupt"):
        resolve(offline=True)
    assert len(calls) == 1
    resolve()
    assert target.read_bytes() == files[target.name]
    assert len(calls) == 2


@pytest.mark.parametrize("bad_pin", ["archive", "member"])
def test_snap_rejects_mismatches_before_installing_files(tmp_path, snap, bad_pin):
    config, _, _ = snap
    record = config["source_archive"] if bad_pin == "archive" else config["source_files"][-1]
    record["sha256"] = "0" * 64
    with pytest.raises(artifacts.DatasetArtifactError, match="corrupt"):
        artifacts.resolve_curated_dataset_dir("lastfm_asia", config, tmp_path)
    assert not list(tmp_path.iterdir())
