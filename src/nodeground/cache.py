"""Pinned, verified Hugging Face result packages with an offline local cache."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

from .integrity import sha256
from .paths import CACHE_ROOT

PACKAGE_FILES = ("manifest.json", "results.parquet", "trials.parquet")
_COMMIT = re.compile(r"[0-9a-fA-F]{40}")


class ResultCacheError(RuntimeError):
    """A result package could not be fetched or published."""


class PackageAuthenticationError(ResultCacheError):
    """The Hub rejected authentication or permission."""


class PackageNotFoundError(ResultCacheError):
    """The requested repository, revision or file was not found."""


class PackageNetworkError(ResultCacheError):
    """The Hub request failed before obtaining a verified package."""


class PackageIntegrityError(ResultCacheError):
    """The package or its cached provenance failed verification."""


class PackageIncompleteError(PackageIntegrityError):
    """Only complete result packages can be reused or published."""


class PackageSettingsError(ResultCacheError):
    """The package records a different execution request."""


class PackageOfflineError(ResultCacheError):
    """No verified local package is available for an offline request."""


class PackageConflictError(ResultCacheError):
    """The destination revision changed before publication."""


@dataclass(frozen=True)
class CachedPackage:
    """A loaded package and remote provenance stored outside its manifest."""

    root: Path
    manifest: dict
    results: object
    trials: object
    provenance: dict

    @property
    def cache_source(self):
        return {"repo_id": self.provenance["repo_id"],
                "revision": self.provenance["requested_revision"],
                "commit_sha": self.provenance["revision"],
                "path": self.provenance["path"],
                "manifest_sha256": self.provenance["manifest_sha256"]}

    def __post_init__(self):
        self.results.attrs["cache_source"] = self.cache_source


def _hub():
    try:
        import huggingface_hub
    except ImportError as error:
        raise ResultCacheError(
            "Hugging Face access requires the optional nodeground[hub] installation."
        ) from error
    return huggingface_hub


def _safe_destination(repo_id, path):
    if not isinstance(repo_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?", repo_id
    ) or any(part in {".", ".."} for part in repo_id.split("/")):
        raise ValueError("Invalid Hugging Face repository ID")
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path:
        raise ValueError("Package path must be a safe relative POSIX path")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts) or PurePosixPath(path).is_absolute():
        raise ValueError("Package path must be a safe relative POSIX path")
    return repo_id, path


def _revision(value):
    if not isinstance(value, str) or not value or value.strip() != value or "\x00" in value:
        raise ValueError("A nonempty Hugging Face revision is required")
    return value


def _commit(value):
    if not isinstance(value, str) or not _COMMIT.fullmatch(value):
        raise PackageIntegrityError("The Hub did not return a full commit SHA")
    return value.lower()




def _namespace(repo_id, path, cache_dir):
    base = CACHE_ROOT / "result-packages" if cache_dir is None else Path(cache_dir).expanduser()
    identity = hashlib.sha256(f"{repo_id}\0{path}".encode()).hexdigest()
    return base / identity


def _reference_path(namespace, revision):
    return namespace / "refs" / (hashlib.sha256(revision.encode()).hexdigest() + ".json")


def _json_read(path):
    try:
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict):
            raise ValueError("JSON object required")
        return value
    except (OSError, ValueError) as error:
        raise PackageIntegrityError(f"Invalid cached package metadata: {Path(path).name}") from error


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _cache_lock(namespace):
    """Serialize promotion and ref updates while retaining atomic package directories."""
    namespace.mkdir(parents=True, exist_ok=True)
    with (namespace / ".lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.write(b"0")
            stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _manifest(root, expected_request):
    from .package import request_fingerprint

    manifest = _json_read(root / "manifest.json")
    if manifest.get("schema_version") != "nodeground.package.v1":
        raise PackageIntegrityError("Unsupported result package schema")
    if manifest.get("status") != "complete":
        raise PackageIncompleteError("The result package is partial; a complete package is required")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"results.parquet", "trials.parquet"}:
        raise PackageIntegrityError("Result package must contain exactly results and trials records")
    if expected_request is not None and manifest.get("request_sha256") != request_fingerprint(
        expected_request
    ):
        raise PackageSettingsError("Result package execution settings do not match the request")
    return manifest


def _load(root, expected_request):
    from .package import load_package

    _manifest(root, expected_request)
    try:
        return load_package(root, require_complete=True, expected_request=expected_request)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PackageIntegrityError(f"Result package verification failed: {error}") from error


def _cached(namespace, repo_id, path, commit, expected_request, requested_revision):
    directory = namespace / "revisions" / commit
    if not directory.exists():
        return None
    receipt = _json_read(directory / "provenance.json")
    if any(receipt.get(key) != value for key, value in
           (("repo_id", repo_id), ("path", path), ("revision", commit))):
        raise PackageIntegrityError("Cached result package provenance does not match its location")
    root = directory / "package"
    if sha256(root / "manifest.json") != receipt.get("manifest_sha256"):
        raise PackageIntegrityError("Cached result package manifest checksum mismatch")
    package = _load(root, expected_request)
    provenance = {**receipt, "requested_revision": requested_revision}
    return CachedPackage(package.root, package.manifest, package.results, package.trials, provenance)


def _hub_failure(error, action):
    status = getattr(getattr(error, "response", None), "status_code", None)
    names = {cls.__name__ for cls in type(error).__mro__}
    if status in {401, 403} or "GatedRepoError" in names:
        failure = PackageAuthenticationError
        detail = "Authentication or permission denied"
    elif status == 404 or names & {
        "RepositoryNotFoundError", "RevisionNotFoundError", "EntryNotFoundError",
        "RemoteEntryNotFoundError",
    }:
        failure = PackageNotFoundError
        detail = "Repository, revision or package file not found or not visible"
    elif status in {409, 412}:
        failure = PackageConflictError
        detail = "Destination revision changed; retry with its current parent commit"
    else:
        failure = PackageNetworkError
        detail = "Hugging Face request failed"
    raise failure(f"{detail} while {action}") from error


def _resolve(hub, repo_id, revision):
    try:
        info = hub.HfApi().repo_info(repo_id, repo_type="dataset", revision=revision)
    except Exception as error:
        _hub_failure(error, "resolving the result package revision")
    return _commit(getattr(info, "sha", None))


def _promote(stage, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if destination.exists():
        backup = Path(tempfile.mkdtemp(prefix=".replaced-", dir=destination.parent))
        backup.rmdir()
        os.replace(destination, backup)
    try:
        os.replace(stage, destination)
    except BaseException:
        if backup is not None:
            os.replace(backup, destination)
        raise
    if backup is not None:
        shutil.rmtree(backup)


def fetch_package(repo_id, *, revision, path="experiment_results/v1", cache_dir=None,
                  offline=False, expected_request=None):
    """Resolve and verify a complete package, or verify its offline cache.

    Resolve mutable refs online and recheck cached bytes and settings on every use.
    Keep provenance outside the package so local and published manifests match.
    """
    repo_id, path = _safe_destination(repo_id, path)
    revision = _revision(revision)
    namespace = _namespace(repo_id, path, cache_dir)
    with _cache_lock(namespace):
        if offline:
            if _COMMIT.fullmatch(revision):
                commit = revision.lower()
            else:
                reference = _reference_path(namespace, revision)
                if not reference.is_file():
                    raise PackageOfflineError(
                        "No verified cached package for this revision; fetch it online first"
                    )
                receipt = _json_read(reference)
                if any(receipt.get(key) != value for key, value in
                       (("repo_id", repo_id), ("path", path), ("requested_revision", revision))):
                    raise PackageIntegrityError("Cached revision reference does not match the request")
                commit = _commit(receipt.get("revision"))
            try:
                package = _cached(namespace, repo_id, path, commit, expected_request, revision)
            except (OSError, PackageIntegrityError) as error:
                raise PackageIntegrityError(
                    "Cached package is corrupt or incomplete; fetch it online to repair it"
                ) from error
            if package is None:
                raise PackageOfflineError(
                    "No verified cached package for this commit; fetch it online first"
                )
            return package

        hub = _hub()
        commit = _resolve(hub, repo_id, revision)
        try:
            package = _cached(namespace, repo_id, path, commit, expected_request, revision)
        except (OSError, PackageIntegrityError):
            package = None
        if package is None:
            with tempfile.TemporaryDirectory(prefix=".download-", dir=namespace) as temporary:
                stage = Path(temporary) / "revision"
                root = stage / "package"
                root.mkdir(parents=True)
                for name in PACKAGE_FILES:
                    try:
                        downloaded = hub.hf_hub_download(
                            repo_id, f"{path}/{name}", repo_type="dataset", revision=commit,
                            cache_dir=namespace / "hub", force_download=True,
                        )
                    except Exception as error:
                        _hub_failure(error, f"downloading {name}")
                    shutil.copyfile(downloaded, root / name)
                    if name == "manifest.json":
                        _manifest(root, expected_request)
                verified = _load(root, expected_request)
                receipt = {"repo_id": repo_id, "path": path, "revision": commit,
                           "manifest_sha256": sha256(root / "manifest.json")}
                _json_write(stage / "provenance.json", receipt)
                destination = namespace / "revisions" / commit
                _promote(stage, destination)
                package = CachedPackage(
                    (destination / "package").resolve(), verified.manifest, verified.results,
                    verified.trials, {**receipt, "requested_revision": revision},
                )
        _json_write(_reference_path(namespace, revision), {
            **package.provenance, "requested_revision": revision,
        })
        return package


def publish_package(root, *, repo_id, path, revision="main",
                    message="Publish NodeGround result package", parent_commit=None):
    """Validate and publish exactly the package files with an optimistic parent check."""
    repo_id, path = _safe_destination(repo_id, path)
    revision = _revision(revision)
    root = Path(root)
    package = _load(root, None)
    hub = _hub()
    current = _resolve(hub, repo_id, revision)
    parent = current if parent_commit is None else _commit(parent_commit)
    if current != parent:
        raise PackageConflictError("Destination revision does not match the expected parent commit")
    with tempfile.TemporaryDirectory(prefix="nodeground-publish-") as temporary:
        stage = Path(temporary)
        for name in PACKAGE_FILES:
            shutil.copyfile(package.root / name, stage / name)
        if sha256(stage / "manifest.json") != sha256(package.root / "manifest.json"):
            raise PackageIntegrityError("Result package manifest changed during publication staging")
        staged = _load(stage, None)
        operations = [
            hub.CommitOperationAdd(path_in_repo=f"{path}/{name}", path_or_fileobj=stage / name)
            for name in PACKAGE_FILES
        ]
        try:
            result = hub.HfApi().create_commit(
                repo_id, repo_type="dataset", revision=revision, operations=operations,
                commit_message=message, parent_commit=parent,
            )
        except Exception as error:
            _hub_failure(error, "publishing the result package")
    published = _commit(getattr(result, "oid", None))
    return {"repo_id": repo_id, "path": path, "revision": published, "commit_sha": published,
            "parent_commit": parent, "commit_url": str(getattr(result, "commit_url", "")),
            "request_sha256": staged.manifest["request_sha256"]}
