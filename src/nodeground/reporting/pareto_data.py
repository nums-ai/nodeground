"""Convert saved resource comparison rows into validated Pareto points."""
from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from nodeground.protocol import protocol


SPLIT_NAMES = {
    "10-10-80": "10/10/80",
    "50-25-25": "50/25/25",
}


RESOURCE_NAMES = {
    "fit_seconds": "Fit time",
    "prediction_seconds": "Prediction time",
    "workflow_seconds": "Workflow time",
    "fit_peak_memory": "Fit peak CUDA memory",
    "prediction_peak_memory": "Prediction peak CUDA memory",
    "workflow_peak_memory": "Workflow peak CUDA memory",
}


@dataclass(frozen=True)
class ParetoPoint:
    config_id: str
    family: str
    method: str
    variant: str
    label_ratio: str
    resource: str
    improvability_pct: float
    improvability_ci95_low_pct: float
    improvability_ci95_high_pct: float
    mro_log2: float
    cost_multiplier: float
    performance_imputed_pct: float = 0.0
    resource_imputed_pct: float = 0.0

    @property
    def imputed(self) -> bool:
        return self.performance_imputed_pct > 0.0 or self.resource_imputed_pct > 0.0

    @property
    def key(self) -> tuple[str, str, str]:
        return self.family, self.method, self.variant


def _expected_resource_count(resource: str) -> int:
    definition = protocol()
    configurations = list(definition["configurations"])
    if resource in {"fit_seconds", "prediction_seconds", "workflow_seconds",
                    "workflow_peak_memory"}:
        return len(configurations)
    ineligible = set(
        dict(definition["resources"])[resource].get("ineligible_configurations", ())
    )
    return sum(
        1
        for config in configurations
        if str(config["id"]) not in ineligible
    )


def load_pareto_points(
    resource: str,
    label_ratio: str,
    *,
    rows: Iterable[Mapping[str, object]] | pd.DataFrame | None = None,
    pareto_path: Path | None = None,
    expected_count: int | None = None,
) -> list[ParetoPoint]:
    """Load explicit CSV inputs or convert analysis rows directly in memory."""
    if resource not in RESOURCE_NAMES:
        raise ValueError(f"Unknown resource: {resource!r}")
    if label_ratio not in SPLIT_NAMES:
        raise ValueError(f"Unknown label ratio: {label_ratio!r}")
    if rows is None:
        if pareto_path is None:
            raise ValueError("Pareto rows or an input path are required")
        if not pareto_path.is_file():
            raise FileNotFoundError(f"Missing Pareto input: {pareto_path}")
        with pareto_path.open(newline="", encoding="utf-8") as handle:
            frame = pd.DataFrame(csv.DictReader(handle))
    else:
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    records = frame.to_dict("records")
    points: list[ParetoPoint] = []
    for row in records:
        if row["resource"] != resource or row["label_ratio"] != label_ratio:
            continue
        points.append(
            ParetoPoint(
                config_id=row["config_id"],
                family=row["family"],
                method=row["method"],
                variant=row["variant"],
                label_ratio=row["label_ratio"],
                resource=row["resource"],
                improvability_pct=float(row["improvability_pct"]),
                improvability_ci95_low_pct=float(row["improvability_ci95_low_pct"]),
                improvability_ci95_high_pct=float(row["improvability_ci95_high_pct"]),
                mro_log2=float(row["mro_log2"]),
                cost_multiplier=float(row["cost_multiplier"]),
                performance_imputed_pct=float(row.get("performance_imputed_pct", 0.0) or 0.0),
                resource_imputed_pct=float(row.get("resource_imputed_pct", 0.0) or 0.0),
            )
        )
    expected = expected_count
    if expected is None:
        expected = _expected_resource_count(resource)
    if len(points) != expected:
        raise RuntimeError(
            f"Expected {expected} complete Pareto points for {resource}/{label_ratio}, found {len(points)}"
        )
    return points
