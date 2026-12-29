"""Fetch and verify curated dataset artifacts used by NodeGround."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from nodeground.data.catalog import tag_file_lock

DEEZER_FILE = {
    "size_bytes": 17_674_940,
    "sha256": "778fa1dcc4296556097735c6bc4ee4af9e93c209a8b76695e8af570b34d71abb",
}


class DatasetArtifactError(RuntimeError):
    """Raised when a curated dataset artifact cannot be fetched or verified."""


def _safe_relative_path(value: object, *, label: str) -> PurePosixPath:
    text = str(value)
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise DatasetArtifactError(f"Unsafe {label} path: {text!r}")
    return path


def _open_verified_file(path: Path, record: Mapping[str, object], *, label: str) -> BinaryIO:
    """Keep the verified handle open so that a path replacement cannot change the input."""
    try:
        expected_size = int(record.get("size_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise DatasetArtifactError(f"Invalid size for {label}: {path}") from exc
    error = f"Missing or corrupt {label}: {path}"
    if not path.is_file():
        raise DatasetArtifactError(error)
    stream = path.open("rb")
    try:
        if (os.fstat(stream.fileno()).st_size != expected_size
                or hashlib.file_digest(stream, "sha256").hexdigest() != record.get("sha256")):
            raise DatasetArtifactError(error)
        stream.seek(0)
        return stream
    except BaseException:
        stream.close()
        raise


def _verify_file(path: Path, record: Mapping[str, object], *, label: str) -> None:
    _open_verified_file(path, record, label=label).close()


@contextmanager
def open_tag_file(
    dataset_dir: str | Path, filename: str, *, local_files_only: bool = False,
) -> Iterator[BinaryIO]:
    """Verify cached and freshly downloaded TAG inputs before parsing them."""
    lock = tag_file_lock()
    record = lock["files"].get(filename)
    if record is None:
        raise DatasetArtifactError(f"Unpinned TAG file: {filename}")
    path = Path(dataset_dir) / _safe_relative_path(filename, label="TAG file")
    try:
        stream = _open_verified_file(path, record, label="TAG file")
    except DatasetArtifactError:
        if local_files_only:
            raise
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=lock["repo_id"], repo_type="dataset", revision=lock["revision"],
            filename=filename, local_dir=dataset_dir, force_download=path.exists(),
        )
        stream = _open_verified_file(Path(downloaded), record, label="TAG file")
    with stream:
        yield stream


def open_deezer_file() -> BinaryIO:
    """Read the historical PyG input only from a user-supplied file."""
    value = os.environ.get("NODEGROUND_DEEZER_NPZ")
    if not value:
        raise DatasetArtifactError(
            "Set NODEGROUND_DEEZER_NPZ to your local deezer_europe.npz "
            "or pass --exclude-datasets deezer. See docs/datasets.md#deezer-europe."
        )
    try:
        return _open_verified_file(Path(value).expanduser(), DEEZER_FILE, label="Deezer NPZ")
    except (OSError, DatasetArtifactError) as error:
        raise DatasetArtifactError(
            f"Cannot verify NODEGROUND_DEEZER_NPZ={value}. "
            f"Expected the historical deezer_europe.npz with SHA-256 {DEEZER_FILE['sha256']}."
        ) from error


def _download_url(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{target.name}.",
            suffix=".part",
            dir=target.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, temporary)
        os.replace(temporary_path, target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _download_upstream_zip(
    dataset_name: str,
    root: Path,
    archive: Mapping[str, object],
    missing: list[tuple[Path, Mapping[str, object]]],
) -> None:
    """Verify the archive and stage only the registered files before replacing cache entries."""
    url = str(archive.get("url", ""))
    if not url.startswith("https://"):
        raise DatasetArtifactError(f"Invalid HTTPS source URL for {dataset_name!r}: {url!r}")
    directory = _safe_relative_path(archive.get("directory", ""), label="archive directory")
    root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            staging = Path(temporary)
            source = staging / "source.zip"
            _download_url(url, source)
            _verify_file(source, archive, label=f"{dataset_name} archive")
            with ZipFile(source) as bundle:
                for target, record in missing:
                    relative = target.relative_to(root)
                    member = bundle.getinfo((directory / relative).as_posix())
                    if member.file_size != record["size_bytes"]:
                        raise DatasetArtifactError(f"Unexpected size for {member.filename}")
                    staged = staging / relative
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as src, staged.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    _verify_file(staged, record, label=f"{dataset_name} source file")
            for target, _ in missing:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging / target.relative_to(root), target)
    except (OSError, KeyError, BadZipFile) as exc:
        raise DatasetArtifactError(
            f"Could not download or read {dataset_name!r} archive from {url}: {exc}"
        ) from exc


def ensure_upstream_dataset(
    dataset_name: str,
    dataset_config: Mapping[str, object],
    dataset_dir: str | Path,
    *, local_files_only: bool = False,
) -> Path:
    """Download and verify the files of a source-hosted curated dataset."""
    root = Path(dataset_dir).expanduser().resolve()
    records = dataset_config.get("source_files")
    if not isinstance(records, list) or not records:
        raise DatasetArtifactError(f"Dataset {dataset_name!r} has no upstream file records")

    missing = []
    for record in records:
        if not isinstance(record, Mapping):
            raise DatasetArtifactError(f"Invalid upstream file record for {dataset_name!r}")
        relative = _safe_relative_path(record.get("path", ""), label="upstream file")
        target = root.joinpath(*relative.parts)
        try:
            _verify_file(target, record, label=f"{dataset_name} source file")
        except DatasetArtifactError:
            if local_files_only:
                raise
            missing.append((target, record))

    if not missing:
        return root
    archive = dataset_config.get("source_archive")
    if isinstance(archive, Mapping):
        _download_upstream_zip(dataset_name, root, archive, missing)
        return root

    for target, record in missing:
        url = str(record.get("url", ""))
        if not url.startswith("https://"):
            raise DatasetArtifactError(f"Invalid HTTPS source URL for {dataset_name!r}: {url!r}")
        try:
            _download_url(url, target)
            _verify_file(target, record, label=f"{dataset_name} source file")
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise DatasetArtifactError(
                f"Could not download or verify {dataset_name!r} source file from {url}"
            ) from exc
    return root


def resolve_curated_dataset_dir(
    dataset_name: str,
    dataset_config: Mapping[str, object],
    dataset_dir: str | Path,
    *, local_files_only: bool = False,
) -> Path:
    """Resolve a curated dataset through its registered distribution channel."""
    distribution = str(dataset_config.get("distribution", ""))
    if distribution == "upstream_files":
        return ensure_upstream_dataset(
            dataset_name, dataset_config, dataset_dir, local_files_only=local_files_only,
        )
    raise DatasetArtifactError(
        f"Unsupported distribution {distribution!r} for curated dataset {dataset_name!r}"
    )


__all__ = [
    "DatasetArtifactError",
    "ensure_upstream_dataset",
    "open_deezer_file",
    "open_tag_file",
    "resolve_curated_dataset_dir",
]
