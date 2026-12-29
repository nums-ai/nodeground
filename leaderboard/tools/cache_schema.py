"""Project shared analysis into the fields consumed by the static website."""

TIME_RESOURCES = ("fit_seconds", "prediction_seconds", "workflow_seconds")

# Native leaderboard column order is retained for statistical fingerprints.
LEADERBOARD_FIELDS = (
    "label_ratio", "mode", "config_id", "family", "method", "variant",
    "display_name", "datasets", "runs", "elo_rating", "elo_ci95_low",
    "elo_ci95_high", "mean_rank", "mean_winrate", "improvability_pct",
    "improvability_ci95_low_pct", "improvability_ci95_high_pct", "mro_log2",
    "cost_multiplier", "median_workflow_seconds", "performance_imputed_pct",
    "resource_imputed_pct", "failed_runs", "source",
)


def resource_payload(resources):
    if not set(TIME_RESOURCES).issubset(resources):
        raise ValueError("Website resources require all three time phases")
    return {key: value for key, value in resources.items() if key in TIME_RESOURCES}


def dataset_payload(rows):
    return [{**row, "resources": resource_payload(row["resources"])} for row in rows]


def view_payload(views):
    return [{**view, "leaderboard": dataset_payload(view["leaderboard"])} for view in views]


def metric_payload(rows):
    return [{**row, "metrics": {key: value for key, value in row["metrics"].items() if key != "primary"}}
            for row in rows]


def primary_views(views):
    return [view for view in views if view["metric_id"] == "primary" and view["label_ratio"] != "both"]
