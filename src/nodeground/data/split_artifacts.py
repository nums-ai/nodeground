"""Fetch and load immutable benchmark split releases."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from functools import cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

from nodeground.integrity import sha256
from nodeground.paths import CACHE_ROOT, PACKAGE_ROOT

SPLIT_ARTIFACT_SCHEMA_VERSION = "nodeground.split-artifact.v1"
SPLIT_RELEASE_SCHEMA_VERSION = "nodeground.split-release.v1"
SUPPORTED_SPLIT_ARTIFACT_SCHEMAS = {SPLIT_ARTIFACT_SCHEMA_VERSION}
SUPPORTED_SPLIT_RELEASE_SCHEMAS = {SPLIT_RELEASE_SCHEMA_VERSION}
DEFAULT_SPLIT_CACHE_ROOT = CACHE_ROOT / "huggingface"
DEFAULT_SPLIT_RELEASES = {
    "v1": {
        "repo_id": "nums-ai/nodeground",
        "revision": "13b643eb214fbd8f8a78ded717068e22d1650eec",
        "path": "splits/v1",
        "release_id": "splits-v1",
        "manifest_sha256": "3889e1e7e75699cb6932b624cd1bc6f7f3700af56fb926b52d5c51c96a106c3c",
    }
}


class SplitReleaseError(RuntimeError):
    """Raised when a split release cannot be fetched or verified."""




def _safe_relative_path(value: object, *, label: str) -> PurePosixPath:
    text = str(value)
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise SplitReleaseError(f"Unsafe {label} path in split manifest: {text!r}")
    return path


def _load_manifest(release_root: Path) -> dict[str, object]:
    path = release_root / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitReleaseError(f"Cannot read split release manifest {path}: {exc}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") not in SUPPORTED_SPLIT_RELEASE_SCHEMAS
    ):
        raise SplitReleaseError(f"Unsupported split release manifest: {path}")
    return manifest


def _verify_source_file(
    release_root: Path,
    record: Mapping[str, object],
    *,
    repo_root: Path,
    label: str,
) -> Path:
    released_path = release_root.joinpath(
        *_safe_relative_path(record.get("path", ""), label=label).parts
    )
    expected_hash = str(record.get("sha256", ""))
    if not released_path.is_file() or sha256(released_path) != expected_hash:
        raise SplitReleaseError(f"Released {label} is missing or corrupt: {released_path}")

    source_path = repo_root.joinpath(
        *_safe_relative_path(record.get("source_path", ""), label=f"local {label}").parts
    )
    if not source_path.is_file() or sha256(source_path) != expected_hash:
        raise SplitReleaseError(
            f"Local {label} does not match the registered split release: {source_path}"
        )
    return released_path


def verify_benchmark_split_release(
    release_root: str | Path,
    *,
    benchmark: str,
    release_id: str,
    repo_root: str | Path = PACKAGE_ROOT,
    dataset: str | None = None,
    label_regime: str | None = None,
) -> dict[str, object]:
    """Check the entire release index and verify the requested files (all by default)."""
    root = Path(release_root).expanduser().resolve()
    manifest = _load_manifest(root)
    if manifest.get("benchmark") != benchmark or manifest.get("release_id") != release_id:
        raise SplitReleaseError(
            f"Split release identity mismatch in {root / 'manifest.json'}"
        )

    source = manifest.get("source")
    if not isinstance(source, Mapping):
        raise SplitReleaseError("Split release manifest has no source records")
    benchmark_record = source.get("benchmark_definition")
    lock_record = source.get("benchmark_lock")
    if not isinstance(benchmark_record, Mapping) or not isinstance(lock_record, Mapping):
        raise SplitReleaseError("Split release manifest has invalid source records")
    local_repo = Path(repo_root).expanduser().resolve()
    benchmark_path = _verify_source_file(
        root,
        benchmark_record,
        repo_root=local_repo,
        label="benchmark definition",
    )
    _verify_source_file(
        root,
        lock_record,
        repo_root=local_repo,
        label="benchmark lock",
    )

    try:
        definition = json.loads(benchmark_path.read_text(encoding="utf-8"))
        datasets = {str(value) for value in definition["datasets"]}
        regimes = {str(value) for value in definition["label_regimes"]}
        indices = [int(value) for value in definition["indices"]]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise SplitReleaseError(f"Invalid released benchmark definition: {exc}") from exc

    expected_paths = {
        f"artifacts/{regime}/{dataset}.npz"
        for regime in regimes
        for dataset in datasets
    }
    if dataset is not None and dataset not in datasets:
        raise SplitReleaseError(f"Unknown split dataset: {dataset}")
    if label_regime is not None and label_regime not in regimes:
        raise SplitReleaseError(f"Unknown label regime: {label_regime}")
    records = manifest.get("files")
    if not isinstance(records, list):
        raise SplitReleaseError("Split release manifest files must be a list")

    actual_paths: set[str] = set()
    total_bytes = 0
    for record in records:
        if not isinstance(record, Mapping):
            raise SplitReleaseError("Invalid split artifact record")
        relative = _safe_relative_path(record.get("path", ""), label="artifact")
        relative_text = relative.as_posix()
        if relative_text in actual_paths:
            raise SplitReleaseError(f"Duplicate split artifact record: {relative_text}")
        actual_paths.add(relative_text)
        target = root.joinpath(*relative.parts)
        try:
            expected_size = int(record.get("size_bytes", -1))
            recorded_indices = [int(index) for index in record.get("split_indices", [])]
        except (TypeError, ValueError) as exc:
            raise SplitReleaseError(f"Invalid split artifact record: {relative_text}") from exc
        if recorded_indices != indices:
            raise SplitReleaseError(f"Split indices do not match the benchmark: {relative_text}")
        if relative_text != f"artifacts/{record.get('label_regime')}/{record.get('dataset')}.npz":
            raise SplitReleaseError(f"Split path does not match metadata: {relative_text}")
        total_bytes += expected_size
        if dataset is not None and record["dataset"] != dataset:
            continue
        if label_regime is not None and record["label_regime"] != label_regime:
            continue
        expected_hash = str(record.get("sha256", ""))
        if (
            not target.is_file()
            or target.stat().st_size != expected_size
            or sha256(target) != expected_hash
        ):
            raise SplitReleaseError(f"Split artifact is missing or corrupt: {target}")
        try:
            with np.load(target, allow_pickle=False) as artifact:
                expected_metadata = {
                    "benchmark": benchmark,
                    "label_regime": str(record.get("label_regime", "")),
                    "dataset": str(record.get("dataset", "")),
                    "ratio_tag": str(record.get("ratio_tag", "")),
                    "num_nodes": int(record.get("num_nodes", -1)),
                }
                mismatched = {
                    key: (expected, artifact[key].item() if key in artifact else None)
                    for key, expected in expected_metadata.items()
                    if key not in artifact or artifact[key].item() != expected
                }
                artifact_schema = (
                    artifact["schema_version"].item()
                    if "schema_version" in artifact
                    else None
                )
                if artifact_schema not in SUPPORTED_SPLIT_ARTIFACT_SCHEMAS:
                    mismatched["schema_version"] = (
                        sorted(SUPPORTED_SPLIT_ARTIFACT_SCHEMAS),
                        artifact_schema,
                    )
                missing_indices = [
                    int(index)
                    for index in list(record.get("split_indices", []) or [])
                    if f"idx{int(index):03d}" not in artifact
                    or f"idx{int(index):03d}_seed" not in artifact
                ]
        except (OSError, TypeError, ValueError) as exc:
            raise SplitReleaseError(f"Invalid split artifact metadata: {target}") from exc
        if mismatched or missing_indices:
            raise SplitReleaseError(
                f"Split artifact metadata mismatch: {target}; "
                f"fields={mismatched}, missing_indices={missing_indices}"
            )

    if actual_paths != expected_paths:
        missing = sorted(expected_paths - actual_paths)
        extra = sorted(actual_paths - expected_paths)
        raise SplitReleaseError(
            f"Split release coverage mismatch: missing={missing}, extra={extra}"
        )

    expected_counts = {
        "datasets": len(datasets),
        "label_regimes": len(regimes),
        "artifacts": len(expected_paths),
        "splits": len(expected_paths) * len(indices),
        "total_bytes": total_bytes,
    }
    counts = manifest.get("counts")
    try:
        actual_counts = {
            key: int(counts.get(key, -1))
            for key in expected_counts
        } if isinstance(counts, Mapping) else {}
    except (TypeError, ValueError):
        actual_counts = {}
    if actual_counts != expected_counts:
        raise SplitReleaseError("Split release manifest counts do not match its files")
    return {"ok": True, "benchmark": benchmark, "release_id": release_id, **expected_counts}


@cache
def _download_benchmark_split_release(
    benchmark: str,
    cache_dir: str,
    local_files_only: bool,
) -> Path:
    release = DEFAULT_SPLIT_RELEASES[benchmark]
    try:
        from huggingface_hub import constants, snapshot_download
    except ImportError as exc:
        raise SplitReleaseError(
            "Downloading benchmark splits requires `nodeground[benchmark]` or `nodeground[hub]`."
        ) from exc
    try:
        snapshot_root = Path(
            snapshot_download(
                repo_id=release["repo_id"],
                repo_type="dataset",
                revision=release["revision"],
                allow_patterns=[f"{release['path']}/**"],
                cache_dir=cache_dir,
                local_files_only=local_files_only or constants.HF_HUB_OFFLINE,
            )
        )
    except Exception as exc:
        raise SplitReleaseError(
            f"Could not fetch fixed split release {release['release_id']!r} from "
            f"{release['repo_id']!r}. Check network/cache availability and, for private "
            "repositories, authenticate with `uv run --extra hub hf auth login` or set HF_TOKEN. "
            "Official benchmark splits will not be regenerated."
        ) from exc
    return snapshot_root.joinpath(
        *_safe_relative_path(release["path"], label="release").parts
    )


def ensure_benchmark_split_release(
    benchmark: str,
    *,
    cache_dir: str | Path = DEFAULT_SPLIT_CACHE_ROOT,
    local_files_only: bool = False,
    dataset: str | None = None,
    label_regime: str | None = None,
) -> Path:
    """Fetch, verify, and cache the immutable HF split release."""
    benchmark = str(benchmark)
    release = DEFAULT_SPLIT_RELEASES.get(benchmark)
    if release is None:
        raise SplitReleaseError(f"No split release is registered for benchmark {benchmark!r}")
    release_root = _download_benchmark_split_release(
        benchmark,
        str(Path(cache_dir).expanduser().resolve()),
        bool(local_files_only),
    )
    manifest_path = release_root / "manifest.json"
    if not manifest_path.is_file() or sha256(manifest_path) != release["manifest_sha256"]:
        raise SplitReleaseError(f"Fixed split manifest is missing or corrupt: {manifest_path}")
    verify_benchmark_split_release(
        release_root,
        benchmark=benchmark,
        release_id=release["release_id"], dataset=dataset, label_regime=label_regime,
    )
    return release_root


def benchmark_split_artifact_path(
    *,
    benchmark: str,
    label_regime: str,
    dataset: str,
    local_files_only: bool = False,
) -> Path:
    for label, value in (("label regime", label_regime), ("dataset", dataset)):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(value)):
            raise SplitReleaseError(f"Unsafe {label}: {value!r}")
    release_root = ensure_benchmark_split_release(
        benchmark, local_files_only=local_files_only, dataset=dataset, label_regime=label_regime,
    )
    return release_root / "artifacts" / str(label_regime) / f"{dataset}.npz"


def load_benchmark_split_artifact(
    path: str | Path,
    *,
    benchmark: str,
    label_regime: str,
    dataset: str,
    ratio_tag: str,
    split_index: int,
    split_seed: int,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Canonical benchmark split artifact is missing: {artifact_path}. "
            "Official benchmark splits are immutable and will not be regenerated."
        )

    with np.load(artifact_path, allow_pickle=False) as artifact:
        expected_metadata = {
            "benchmark": str(benchmark),
            "label_regime": str(label_regime),
            "dataset": str(dataset),
            "ratio_tag": str(ratio_tag),
            "num_nodes": int(n_nodes),
        }
        mismatched = {
            key: (expected, artifact[key].item() if key in artifact else None)
            for key, expected in expected_metadata.items()
            if key not in artifact or artifact[key].item() != expected
        }
        artifact_schema = (
            artifact["schema_version"].item()
            if "schema_version" in artifact
            else None
        )
        if artifact_schema not in SUPPORTED_SPLIT_ARTIFACT_SCHEMAS:
            mismatched["schema_version"] = (
                sorted(SUPPORTED_SPLIT_ARTIFACT_SCHEMAS),
                artifact_schema,
            )
        if mismatched:
            details = ", ".join(
                f"{key}={actual!r} (expected {expected!r})"
                for key, (expected, actual) in sorted(mismatched.items())
            )
            raise ValueError(f"Canonical split metadata mismatch in {artifact_path}: {details}.")

        split_key = f"idx{int(split_index):03d}"
        seed_key = f"{split_key}_seed"
        if split_key not in artifact or seed_key not in artifact:
            raise ValueError(f"Canonical split artifact has no {split_key}: {artifact_path}.")
        stored_seed = int(artifact[seed_key].item())
        if stored_seed != int(split_seed):
            raise ValueError(
                f"Canonical split seed mismatch in {artifact_path}/{split_key}: "
                f"stored={stored_seed}, requested={int(split_seed)}."
            )
        assignment = np.asarray(artifact[split_key], dtype=np.uint8)

    if assignment.shape != (int(n_nodes),):
        raise ValueError(
            f"Canonical split shape mismatch in {artifact_path}: "
            f"expected {(int(n_nodes),)}, got {assignment.shape}."
        )
    if assignment.size and int(assignment.max()) > 3:
        raise ValueError(f"Canonical split contains an invalid assignment in {artifact_path}.")

    values = torch.from_numpy(assignment.copy())
    return values == 1, values == 2, values == 3


__all__ = [
    "DEFAULT_SPLIT_CACHE_ROOT",
    "DEFAULT_SPLIT_RELEASES",
    "SPLIT_ARTIFACT_SCHEMA_VERSION",
    "SPLIT_RELEASE_SCHEMA_VERSION",
    "SplitReleaseError",
    "benchmark_split_artifact_path",
    "ensure_benchmark_split_release",
    "load_benchmark_split_artifact",
    "verify_benchmark_split_release",
]
