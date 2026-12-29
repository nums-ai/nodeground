"""Installed-package inputs and independently configurable writable cache."""
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REFERENCE_ROOT = PACKAGE_ROOT / "reference"


def _cache_root():
    if "NODEGROUND_CACHE_DIR" in os.environ:
        return Path(os.environ["NODEGROUND_CACHE_DIR"]).expanduser()
    base = Path.home() / ".cache"
    current, previous = base / "nodeground", base / "nodeground-public"
    return previous if previous.is_dir() and not current.exists() else current


CACHE_ROOT = _cache_root()


# Native adapters share the public writable cache; frozen installed inputs remain read-only.
FOUNDATION_CACHE_ROOT = CACHE_ROOT / "foundation"
CONFIG_ROOT = Path(os.environ.get(
    "NODEGROUND_CONFIG_DIR", Path.home() / ".config" / "nodeground"
)).expanduser()
INTEGRATIONS_CONFIG_ROOT = CONFIG_ROOT / "integrations"


def source_checkout_root():
    candidate = PACKAGE_ROOT.parents[1]
    return candidate if (candidate / "pyproject.toml").is_file() else None


WORKSPACE_ROOT = source_checkout_root() or Path.cwd()
ARTIFACTS_ROOT = Path(os.environ.get("NODEGROUND_ARTIFACTS_DIR", CACHE_ROOT / "runs")).expanduser()
