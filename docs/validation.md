# Validation and limitations

The v1 checks covered calculations on saved results, compatibility with the published package and a small CPU run on Cora.
The [bundled manifest](../src/nodeground/reference/manifest.json) identifies the input revision and checksums.
Rebuilding a report from these inputs checks the calculations. Reproducing model scores or runtimes requires fresh runs.

## Frozen baseline analysis

The comparison used all 18,360 final observations across 36 configurations, 51 dataset entries, two label ratios and five splits.
Both ratios were analyzed separately under the [evaluation methodology](analysis-contract.md).

| Check | Result |
| --- | --- |
| Raw scores, phase times and CUDA memory peaks | Preserved |
| Elo, intervals, mean rank, win rate and improvability | Matched the reference calculation across all 72 configuration and ratio pairs |
| Effective phase times, workflow costs and relative time overhead (MRO) | Matched the reference calculation |
| Workflow Pareto eligibility | All 36 configurations for each ratio |

The full Elo and Pareto figures and their manifests passed verification.
When interpreting those figures, check the [replacement flags](read-reports.md#distinguish-observations-from-replacements).

- **Scores and time.** The analysis used matched GCN Default values for 536 failed runs and 20 pretraining overlaps. All 556 replacements cover both fit and prediction time.
- **Zero fit peaks.** Among 830 raw zeros, 510 were CPU-only GraphAny fits. The other 320 were known measurement omissions for GraphPFN and G2T-FM. Of these zeros, only the 320 omissions received replacement peaks. Valid measured zeros remain zero.
- **Memory.** Across all replacement reasons, 866 fit peaks and 556 prediction peaks were replaced. In total, 876 workflows had at least one replacement.

## Source-family weighting sensitivity

The leaderboard weights all 51 [dataset entries](datasets.md#model-inputs) equally.
This check gave each of the 41 source families equal weight and divided that weight equally among its entries.

| Diagnostic | 10/10/80 | 50/25/25 |
| --- | ---: | ---: |
| Mean-rank leader with either weighting | GCN2 Tuned | GCN2 Tuned |
| Largest change in leaderboard position by mean rank | 4 | 3 |
| Largest absolute mean-rank change | 2.0543 | 1.4839 |
| Largest absolute win-rate change, percentage points | 5.869 | 4.240 |
| Largest absolute improvability change, percentage points | 3.217 | 3.275 |

For example, GraphPFN moved from ninth to fifth at 10% training labels.
This diagnostic leaves Elo unchanged. It does not establish that source families are independent.

Run the comparison from the repository root with a new output directory.

```bash
uv run python scripts/graph_family_sensitivity.py --output artifacts/graph-family-sensitivity
```

Open `dataset-families.csv` for the mapping and weights and `performance.csv` for changes by configuration.

## Published package contract

The [baseline audit](manage-results.md#audit-the-released-baseline) checked 18,360 final rows, 1,600,822 trials and 10,342 selected-trial links. All selected IDs and parameters matched.
For 12 successful NodePFN rows, the primary test score differed from the selected trial by more than 0.01. Reports use the final scores.

## TAG loader equivalence

For all 11 [TAG datasets](datasets.md#sources-and-verification), node features, labels and edge indices matched the v1 data byte for byte.
The training, validation and test masks also matched across all 110 fixed partitions.

## Execution checks

The [CPU quickstart](getting-started.md#run-gcn-and-compare) completed both GCN configurations on one Cora split. The checks covered package integrity, resume and reporting. They did not include a full benchmark rerun or GPU measurements.
