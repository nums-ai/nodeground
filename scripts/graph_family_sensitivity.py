"""Compare equal-entry and equal-source-family performance on frozen results.

From a source checkout:
    uv run python scripts/graph_family_sensitivity.py --output artifacts/graph-family-sensitivity

Use saved scores without changing results or the equal-entry leaderboard.
The alternative gives each source family equal weight, then weights its entries
and split indices equally. Families need not contain identical graph views.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from nodeground.dataset_metadata import dataset_metadata
from nodeground.integrity import sha256
from nodeground.paths import REFERENCE_ROOT
from nodeground.results import prepare_results
from nodeground.statistics import _tabarena_metrics


def performance_statistics(frame, *, by_family=False):
    """Reuse per-run statistics with entries or source families as task units.

    Equal split counts and entry-specific indices preserve within-family weights
    without averaging scores before comparison.
    """
    identities = ["family", "method", "variant"]
    groups = dict(tuple(frame.groupby(identities, sort=True)))
    keys = sorted(groups)
    if frame.duplicated(identities + ["dataset", "index"]).any():
        raise ValueError("Duplicate configuration/dataset/index")
    counts = frame.groupby(identities + ["dataset"])["index"].nunique()
    if counts.nunique() != 1:
        raise ValueError("Family sensitivity requires equal split coverage per entry")
    datasets = sorted(frame.dataset.unique())
    units = dict(zip(frame.dataset, frame.graph_family)) if by_family else {d: d for d in datasets}
    slots = {dataset: position for position, dataset in enumerate(datasets)}
    width = int(frame["index"].max()) + 1

    def run_key(dataset, index):
        return units[dataset], slots[dataset] * width + int(index)

    runs = sorted({run_key(r.dataset, r.index) for r in frame.itertuples()})
    observations = {
        key: [SimpleNamespace(dataset=run_key(r.dataset, r.index)[0],
                              index=run_key(r.dataset, r.index)[1],
                              test_metric=r.effective_primary_score)
              for r in group.itertuples()]
        for key, group in groups.items()
    }
    ranks, imp, imp_low, imp_high, wins, _ = _tabarena_metrics(observations, keys, runs)
    return pd.DataFrame([
        {"family": key[0], "method": key[1], "variant": key[2],
         "mean_rank": ranks[key], "mean_winrate": wins[key],
         "improvability_pct": imp[key],
         "improvability_ci95_low_pct": imp_low[key],
         "improvability_ci95_high_pct": imp_high[key]}
        for key in keys
    ])


def compare_weightings(results):
    rows = []
    identities = ["family", "method", "variant"]
    for ratio, frame in results.groupby("label_ratio", sort=True):
        entry = performance_statistics(frame).set_index(identities)
        families = performance_statistics(frame, by_family=True).set_index(identities)
        entry["rank_position"] = entry.mean_rank.rank(method="min")
        families["rank_position"] = families.mean_rank.rank(method="min")
        comparison = entry.add_prefix("entry_").join(families.add_prefix("graph_family_"))
        for metric in ["mean_rank", "mean_winrate", "improvability_pct", "rank_position"]:
            comparison[f"delta_{metric}"] = comparison[f"graph_family_{metric}"] - comparison[f"entry_{metric}"]
        comparison["label_ratio"] = ratio
        rows.append(comparison.reset_index())
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("lite", "full"), default="full")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = prepare_results(mode=args.mode)
    metadata = dataset_metadata()[["dataset", "graph_family"]].sort_values("dataset")
    sizes = metadata.groupby("graph_family").dataset.transform("count")
    metadata["entries_in_family"] = sizes
    metadata["entry_weight"] = 1 / len(metadata)
    metadata["graph_family_weight"] = 1 / metadata.graph_family.nunique() / sizes
    metadata.to_csv(args.output / "dataset-families.csv", index=False)
    comparison = compare_weightings(results)
    comparison.to_csv(args.output / "performance.csv", index=False)
    summary = {
        "mode": args.mode, "analysis_protocol": results.attrs["analysis_protocol"],
        "dataset_families_sha256": sha256(args.output / "dataset-families.csv"),
        "dataset_entries": len(metadata),
        "graph_families": int(metadata.graph_family.nunique()),
        "results_sha256": sha256(REFERENCE_ROOT / "results.parquet"),
        "grouping": "Related source corpora, not identical graphs; unmatched entries stay separate.",
        "weighting": "Equal families; equal entries within family; equal split indices within entry.",
        "statistics": "Existing per-run mean rank, pairwise win rate and improvability; no Elo rerating.",
        "intervals": "Existing 100-round seed-0 dataset bootstrap, with family as resampling unit in the alternate analysis.",
        "preserved": "Original scores, imputation policy, configuration field, and default equal-entry leaderboard unchanged.",
        "ratios": {},
    }
    for ratio, frame in comparison.groupby("label_ratio", sort=True):
        summary["ratios"][ratio] = {
            "entry_top_by_mean_rank": frame.loc[frame.entry_mean_rank.idxmin(), ["method", "variant"]].to_dict(),
            "family_top_by_mean_rank": frame.loc[frame.graph_family_mean_rank.idxmin(), ["method", "variant"]].to_dict(),
            "max_absolute_rank_position_change": float(frame.delta_rank_position.abs().max()),
            "max_absolute_mean_rank_change": float(frame.delta_mean_rank.abs().max()),
            "max_absolute_winrate_change": float(frame.delta_mean_winrate.abs().max()),
            "max_absolute_improvability_pp_change": float(frame.delta_improvability_pct.abs().max()),
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
