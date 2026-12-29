"""Canonical dataset storage path helpers."""

from __future__ import annotations

import os
import os.path as osp

from nodeground.paths import CACHE_ROOT

DEFAULT_DATA_VOL_ROOT = str(CACHE_ROOT / "datasets" / "downloaded")
DEFAULT_LOCAL_DATASET_DIR = str(CACHE_ROOT / "datasets" / "local")
DEFAULT_CURATED_DATASET_CACHE = osp.expanduser(os.environ.get(
    "NODEGROUND_DATASET_CACHE", str(CACHE_ROOT / "datasets" / "curated"),
))

LOCAL_STORAGE = "local"
DATA_ROOT_STORAGE = "data_root"
CURATED_CACHE_STORAGE = "curated_cache"


def resolve_dataset_dir(
    *,
    graph_type: str,
    source: str,
    dataset_name: str,
    storage: str,
) -> str:
    storage = str(storage).strip()
    if storage == LOCAL_STORAGE:
        root = DEFAULT_LOCAL_DATASET_DIR
    elif storage == DATA_ROOT_STORAGE:
        root = DEFAULT_DATA_VOL_ROOT
    elif storage == CURATED_CACHE_STORAGE:
        root = DEFAULT_CURATED_DATASET_CACHE
    else:
        raise ValueError(f"Unsupported dataset storage={storage!r}.")

    return osp.join(root, str(graph_type), str(source), str(dataset_name))


__all__ = [
    "CURATED_CACHE_STORAGE",
    "DATA_ROOT_STORAGE",
    "LOCAL_STORAGE",
    "resolve_dataset_dir",
]
