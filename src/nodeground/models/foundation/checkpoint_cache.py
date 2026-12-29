"""Cache and explicit override paths for frozen foundation artifacts."""

from __future__ import annotations

import os
import shutil
import ssl
import urllib.request
from pathlib import Path
from typing import Any

from nodeground.paths import FOUNDATION_CACHE_ROOT


def foundation_model_cache_dir(model_name: str) -> Path:
    return FOUNDATION_CACHE_ROOT / str(model_name)


def foundation_checkpoint_cache_dir(model_name: str) -> Path:
    return foundation_model_cache_dir(model_name) / "checkpoints"


def local_foundation_checkpoint_path(
    model_name: str,
    file_name: str,
    *,
    args: Any | None = None,
) -> Path | None:
    explicit_root = getattr(args, "foundation_checkpoint_dir", None) if args is not None else None
    if not explicit_root:
        return None
    path = Path(explicit_root) / str(model_name) / str(file_name)
    return path if path.exists() else None


def require_download_allowed(args: Any, path: Path) -> None:
    """Prevent cache repair or downloads during prepared execution."""
    if getattr(args, "local_files_only", False):
        raise RuntimeError(
            f"Missing or incompatible prepared Foundation asset: {path}. "
            "Prepare assets before running this method."
        )


__all__ = [
    "foundation_checkpoint_cache_dir",
    "foundation_model_cache_dir",
    "local_foundation_checkpoint_path",
    "require_download_allowed",
]


def download_checkpoint(url: str, destination: Path) -> None:
    """Stage a small checkpoint before replacing its cache file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    context = ssl.create_default_context()
    with urllib.request.urlopen(str(url), context=context) as response:
        tmp_path.write_bytes(response.read())
    tmp_path.replace(destination)


def download_url_to_path(url: str, destination: Path) -> None:
    """Stream a source archive or checkpoint and clean up the staging file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    context = ssl.create_default_context()
    try:
        with (
            urllib.request.urlopen(str(url), context=context) as response,
            temporary.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
