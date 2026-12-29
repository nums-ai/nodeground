"""Verify the NodeGround website inventory and data hashes locally."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .cache_schema import TIME_RESOURCES
else:
    from cache_schema import TIME_RESOURCES


def check_configurations(rows, catalog):
    """Require cache rows to reference the snapshot's configuration catalog."""
    for row in rows:
        identity = catalog.get(row["config_id"])
        if identity is None or any(
            row[key] != identity[key] for key in ("family", "method", "variant") if key in row
        ):
            raise SystemExit("Cached configuration differs from the configuration catalog.")


def check_resources(rows):
    for row in rows:
        if "resources" in row and set(row["resources"]) != set(TIME_RESOURCES):
            raise SystemExit("Website caches require exactly three time resources.")


def verified_files(folder):
    """List the verified files for the local preview and static build."""
    required = [
        "README.md", "LICENSE", "index.html", "styles.css", "app.js",
        "assets/Roboto-Regular.ttf", "assets/Roboto-Medium.ttf",
        "assets/Roboto-Bold.ttf", "assets/Roboto-LICENSE.txt",
        "data/leaderboard.json", "data/metrics.json", "data/comparisons.json",
    ]
    for name in required:
        if not (folder / name).is_file():
            raise SystemExit(f"Missing required file: {name}")
    snapshot = json.loads((folder / "data/leaderboard.json").read_text())
    if snapshot.get("schema_version") != "nodeground.leaderboard.v1":
        raise SystemExit("Unsupported leaderboard snapshot.")
    if "views" in snapshot:
        raise SystemExit("Leaderboard comparisons belong in the metric view files.")
    if len(snapshot["datasets"]) != 51 or len(snapshot["configurations"]) != 36:
        raise SystemExit("Expected the complete released dataset/configuration catalog.")
    if {row["family"] for row in snapshot["configurations"]} != {"supervised", "foundation"}:
        raise SystemExit("Unexpected stored model families.")
    if any(row["config_id"] != "/".join(row[key] for key in ("family", "method", "variant"))
           for row in snapshot["configurations"]):
        raise SystemExit("Configuration IDs differ from their stored identity fields.")
    if any(row["family_label"] != row["family"].title() for row in snapshot["configurations"]):
        raise SystemExit("Configuration family labels differ from their stored families.")
    catalog = {row["config_id"]: row for row in snapshot["configurations"]}
    if len(catalog) != 36:
        raise SystemExit("Configuration catalog has duplicate IDs.")
    inventory = snapshot["metadata"]["data_files"]
    if set(inventory) != set(snapshot["dataset_results_files"].values()):
        raise SystemExit("Detail-file references differ from the recorded inventory.")
    supplement = json.loads((folder / "data/metrics.json").read_text())
    if supplement.get("schema_version") != "nodeground.metric-supplement.v1":
        raise SystemExit("Unsupported metric supplement.")
    metadata = supplement["metadata"]
    for key in ("source_revision", "source_fingerprint", "code_fingerprint"):
        if metadata[key] != snapshot["metadata"][key]:
            raise SystemExit(f"Supplement provenance differs from the base snapshot: {key}")
    if metadata["base_snapshot_sha256"] != hashlib.sha256((folder / "data/leaderboard.json").read_bytes()).hexdigest():
        raise SystemExit("Metric supplement was built from a different base snapshot.")
    extra_inventory = metadata["data_files"]
    references = set(supplement["metric_views_files"].values()) | set(supplement["metric_results_files"].values())
    if set(extra_inventory) != references or set(extra_inventory) & set(inventory):
        raise SystemExit("Metric-file references differ from the recorded inventory.")
    for name, recorded in {**inventory, **extra_inventory}.items():
        path = folder / name
        if path.resolve().parent != folder / "data" or path.is_symlink() or not path.name.startswith(("cells-", "metrics-", "views-")) or path.suffix != ".json":
            raise SystemExit("Unexpected detail-file path.")
        content = path.read_bytes()
        if len(content) != recorded["size_bytes"] or hashlib.sha256(content).hexdigest() != recorded["sha256"]:
            raise SystemExit(f"Detail-file integrity check failed: {name}")
        detail = json.loads(content)
        if "dataset_results" in detail:
            check_configurations(detail["dataset_results"], catalog)
            check_resources(detail["dataset_results"])
            if path.name.startswith("metrics-") and any("primary" in row["metrics"] for row in detail["dataset_results"]):
                raise SystemExit("Primary dataset scores belong in the base detail files.")
        for view in detail.get("views", []):
            check_configurations(view["leaderboard"], catalog)
            check_resources(view["leaderboard"])
    comparisons = json.loads((folder / "data/comparisons.json").read_text())
    if comparisons.get("schema_version") != "nodeground.comparisons.v1":
        raise SystemExit("Unsupported model-comparison cache.")
    comparison_metadata = comparisons["metadata"]
    for key in ("source_revision", "source_fingerprint", "code_fingerprint"):
        if comparison_metadata[key] != snapshot["metadata"][key]:
            raise SystemExit(f"Model-comparison provenance differs: {key}")
    comparison_inputs = {"leaderboard.json", "metrics.json"} | {
        Path(name).name for name in supplement["metric_views_files"].values()
    }
    if set(comparison_metadata["input_files"]) != comparison_inputs:
        raise SystemExit("Model-comparison input inventory differs.")
    for name, recorded in comparison_metadata["input_files"].items():
        if hashlib.sha256((folder / "data" / name).read_bytes()).hexdigest() != recorded:
            raise SystemExit(f"Model-comparison input changed: {name}")
    if comparison_metadata["base_snapshot_sha256"] != comparison_metadata["input_files"]["leaderboard.json"]:
        raise SystemExit("Model-comparison base snapshot hash differs from its input inventory.")
    if comparison_metadata["metric_supplement_sha256"] != comparison_metadata["input_files"]["metrics.json"]:
        raise SystemExit("Model-comparison metric supplement hash differs from its input inventory.")
    expected_views = {
        view["id"] for name in supplement["metric_views_files"].values()
        for view in json.loads((folder / name).read_text())["views"]
    }
    if {view["id"] for view in comparisons["views"]} != expected_views or len(comparisons["views"]) != len(expected_views):
        raise SystemExit("Model-comparison scopes differ from metric views.")
    config_ids = [row["config_id"] for row in snapshot["configurations"]]
    if any(view["config_ids"] != config_ids for view in comparisons["views"]):
        raise SystemExit("Model-comparison configuration identities differ.")
    files = [folder / name for name in sorted(set(required) | set(inventory) | set(extra_inventory))]
    snapshot_hash = hashlib.sha256((folder / "data/leaderboard.json").read_bytes()).hexdigest()
    return required, files, snapshot_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check-only", action="store_true", required=True)
    args = parser.parse_args()
    _, files, snapshot_hash = verified_files(args.folder.resolve())
    print(json.dumps({"status": "passed", "website_files": len(files), "snapshot_sha256": snapshot_hash}, indent=2))


if __name__ == "__main__":
    main()
