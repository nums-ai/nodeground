"""Common I/O helpers shared across dataset backends."""

from __future__ import annotations

import logging
import os
import os.path as osp
import sys
import zipfile
from urllib.request import urlopen

logger = logging.getLogger(__name__)


def prepared_dataset_class(dataset_class):
    """Use the provider's processed cache without downloads or reprocessing."""
    class PreparedDataset(dataset_class):
        def download(self):
            missing = [path for path in self.processed_paths if not osp.isfile(path)]
            if missing:
                raise FileNotFoundError(f"Prepared dataset cache is missing: {missing}")

        def process(self):
            raise FileNotFoundError(f"Prepared dataset cache is missing: {self.processed_paths}")

    PreparedDataset.__name__ = dataset_class.__name__
    return PreparedDataset


def download_url(
    url: str,
    folder: str,
    log: bool = True,
    filename: str | None = None,
    *,
    local_files_only: bool = False,
) -> str:
    if filename is None:
        filename = url.rpartition("/")[2]
        filename = filename if filename[0] == "?" else filename.split("?")[0]

    path = osp.join(folder, filename)
    if osp.exists(path):
        if log and "pytest" not in sys.modules:
            logger.info("Using existing file %s", filename)
        return path

    if local_files_only:
        raise FileNotFoundError(f"Prepared dataset file is missing: {path}")

    if log and "pytest" not in sys.modules:
        logger.info("Downloading %s", url)

    os.makedirs(osp.expanduser(osp.normpath(folder)), exist_ok=True)
    with urlopen(url, timeout=60) as data, open(path, "wb") as handle:
        while True:
            chunk = data.read(10 * 1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    return path


def cleanup_corrupted_archives(directory: str) -> None:
    if not osp.isdir(directory):
        return

    for entry in os.listdir(directory):
        if not entry.lower().endswith(".zip"):
            continue

        path = osp.join(directory, entry)
        try:
            if zipfile.is_zipfile(path):
                continue
        except (OSError, zipfile.BadZipFile) as exc:
            logger.warning("Could not inspect archive %s: %s", path, exc)

        logger.warning("Removing corrupted archive %s", path)
        try:
            os.remove(path)
        except OSError as exc:
            logger.error("Failed to remove corrupted archive %s: %s", path, exc)
