"""Shared metric names and scalar fields for stored and analyzed observations."""

METRICS = {
    "accuracy": "acc", "macro_f1": "macro_f1", "cross_entropy": "ce_loss",
    "auroc": "rocauc", "class1_precision": "precision", "binary_cross_entropy": "bce_loss",
}
SCORES = [f"{name}_{part}" for name in METRICS for part in ("train", "validation", "test")]
COSTS = ["fit_seconds", "prediction_seconds"]
TIME_FIELDS = [*COSTS, "workflow_seconds"]


def validate_metric_ranges(frame):
    """Validate recorded metric scalars without replacing unknown observations."""
    import numpy as np
    import pandas as pd

    def validate(values, column, metric):
        values = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)
        measured = ~np.isnan(values)
        invalid = measured & (~np.isfinite(values) | (values < 0))
        loss = metric in {"cross_entropy", "binary_cross_entropy"}
        if not loss:
            invalid |= measured & (values > 1)
        if invalid.any():
            bounds = "finite and >= 0" if loss else "within 0–1"
            raise ValueError(f"Metric {column} must be {bounds}; got {values[invalid][0]}")

    for metric in METRICS:
        for partition in ("train", "validation", "test"):
            column = f"{metric}_{partition}"
            if column in frame:
                validate(frame[column], column, metric)
