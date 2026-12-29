"""Pinned base checkpoint shared by preparation and GraphPFN inference."""

import hashlib
from pathlib import Path

LIMIX_REPOSITORY = "stableai-org/LimiX-16M"
LIMIX_REVISION = "55a7699eb81c78db2a1ed1d5bc80c8391c0ee051"
LIMIX_FILENAME = "LimiX-16M.ckpt"
LIMIX_SHA256 = "ee6d6ae865821ca790a40a0199d09a662f4509da5e4c26535809432e599e7a52"


def resolve_limix_checkpoint(source_dir: Path, *, local_files_only: bool = False) -> Path:
    """Prefer source-local weights, then use the pinned Hugging Face cache."""
    path = Path(source_dir) / "checkpoints" / LIMIX_FILENAME
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(
            repo_id=LIMIX_REPOSITORY, filename=LIMIX_FILENAME, revision=LIMIX_REVISION,
            local_files_only=local_files_only,
        ))
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != LIMIX_SHA256:
        raise RuntimeError(
            f"GraphPFN LimiX checkpoint SHA256 mismatch for {path}: "
            f"expected {LIMIX_SHA256}, got {digest}."
        )
    return path
