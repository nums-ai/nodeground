"""Verified benchmark scope and shared comparison policies."""

import json

from .paths import REFERENCE_ROOT
from .integrity import verify_reference

RATIOS = {"10-10-80": (0.1, 0.1, 0.8), "50-25-25": (0.5, 0.25, 0.25)}
FALLBACK = "supervised/gcn/default"


def protocol():
    verify_reference(("protocol.json",))
    return json.loads((REFERENCE_ROOT / "protocol.json").read_text())


def analysis_policy():
    """Versioned interpretation of observations; the frozen v1 inputs stay intact."""
    verify_reference(("analysis-v1.json",))
    return json.loads((REFERENCE_ROOT / "analysis-v1.json").read_text())


def format_ratio_tag(train_ratio, val_ratio, test_ratio):
    return f"tr{train_ratio:.2f}_va{val_ratio:.2f}_te{test_ratio:.2f}"
