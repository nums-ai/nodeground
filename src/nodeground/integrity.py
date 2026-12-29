"""Integrity and provenance for the installed analysis inputs."""
import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .paths import PACKAGE_ROOT, REFERENCE_ROOT


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reference_manifest():
    return json.loads((REFERENCE_ROOT / "manifest.json").read_text())


def verify_reference(names=None):
    manifest = reference_manifest()
    selected = manifest["files"] if names is None else names
    for name in selected:
        expected = manifest["files"][name]["sha256"]
        if sha256(REFERENCE_ROOT / name) != expected:
            raise ValueError(f"Bundled analysis input checksum mismatch: {name}")
    return manifest


def dataframe_sha256(frame):
    """Fingerprint values and column order independently of Parquet encoding."""
    return hashlib.sha256(frame.to_csv(index=False, float_format="%.17g").encode()).hexdigest()


def analysis_environment():
    files = {
        str(path.relative_to(PACKAGE_ROOT)): sha256(path)
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
    }
    return {"package_version": __version__, "python_version": platform.python_version(),
            "dependencies": {name: version(name) for name in
                             ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn",
                              "matplotlib", "pillow")},
            "code_files": files,
            "code_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
            "scope": "Analysis environment; not the environment of historical model runs."}


def output_records(root, paths):
    root = Path(root)
    return {str(Path(path).relative_to(root)): {"sha256": sha256(path),
                                               "size_bytes": Path(path).stat().st_size}
            for path in sorted(set(map(Path, paths)))}


def write_artifact_manifest(root, name, metadata, paths):
    """Record only outputs produced by this invocation, including their content hashes."""
    root = Path(root)
    metadata = {**metadata, "artifacts": output_records(root, paths)}
    manifest_path = root / name
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".pending")
    temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    temporary.replace(manifest_path)
    checksums = {**metadata["artifacts"], **output_records(root, [manifest_path])}
    (root / "CHECKSUMS.sha256").write_text("".join(
        f"{checksums[path]['sha256']}  {path}\n" for path in sorted(checksums, key=Path)))
    return metadata


def validate_output_directory(root, *, kind):
    """Allow a fresh directory or outputs belonging to the same command."""
    if kind not in {"report", "audit"}:
        raise ValueError(f"Unknown output artifact kind: {kind}")
    root = Path(root).resolve()
    if not root.exists():
        return root
    if not root.is_dir():
        raise ValueError(f"Output must be a directory: {root}")
    if not any(root.iterdir()):
        return root
    manifest = root / f"{kind}.json"
    message = f"Output is not a NodeGround {kind}: {root}. Choose a new or empty directory."
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(message)
    try:
        metadata = json.loads(manifest.read_text())
        schema = "nodeground.report.v1" if kind == "report" else "nodeground.audit.v1"
        if not isinstance(metadata, dict) or metadata.get("schema_version") != schema:
            raise ValueError(message)
        records = metadata.get("artifacts")
        if not isinstance(records, dict):
            raise ValueError(message)
        for name, record in records.items():
            path = Path(name)
            if (path.is_absolute() or ".." in path.parts or not path.parts
                    or not isinstance(record, dict)
                    or not isinstance(record.get("sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                    or type(record.get("size_bytes")) is not int or record["size_bytes"] < 0):
                raise ValueError(message)
            destination = root / path
            if destination.is_symlink() or not destination.resolve().is_relative_to(root):
                raise ValueError(message)
        foreign = {"run.json", "manifest.json", "experiment.json", "report.json", "audit.json"} - {manifest.name}
        if any((root / name).exists() or (root / name).is_symlink() for name in foreign):
            raise ValueError(message)
        if any(path.is_symlink() for path in root.rglob("*")):
            raise ValueError(message)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        raise ValueError(message) from error
    return root


def verify_artifacts(manifest_path):
    """Detect changed/missing outputs; checksums establish integrity, not authenticity."""
    manifest_path = Path(manifest_path)
    root = manifest_path.parent
    metadata = json.loads(manifest_path.read_text())
    observed = {}
    for name, record in metadata["artifacts"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Output checksum mismatch: {name}")
        if path not in observed:
            observed[path] = sha256(path)
        if observed[path] != record["sha256"]:
            raise ValueError(f"Output checksum mismatch: {name}")
    if manifest_path not in observed:
        observed[manifest_path] = sha256(manifest_path)
    expected = {str(path.relative_to(root)): digest for path, digest in observed.items()}
    recorded = {}
    for line in (root / "CHECKSUMS.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        recorded[name] = digest
    if recorded != expected:
        raise ValueError("Output checksum inventory mismatch")
    return {"manifest": manifest_path.name, "verified_files": len(expected),
            "scope": "Content integrity of recorded outputs; no model-run reproduction claim."}
