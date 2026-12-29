# Read a report

[Documentation](README.md) · [Evaluation methodology](analysis-contract.md) · [How runtime is measured](timing-fields.md)

[View the local leaderboard](../leaderboard/README.md#preview-locally), [export the baseline](getting-started.md#export-the-baseline-without-running-models) or [compare a local run](#select-inputs-and-scope).

## Default output

Open `leaderboard.csv` and choose one `label_ratio`. NodeGround ranks configurations separately for each train/validation/test ratio.
Read the score alongside the success and replacement percentages before comparing runtimes.

| File | What to look for |
| --- | --- |
| `leaderboard.csv` | Performance, success rates, replacements and cost coverage |
| `10-10-80/` or `50-25-25/` | Elo and eligible workflow Pareto figures for that ratio |
| `results.csv` | Original measurements and values used in the analysis for each run |
| `resource-summary.csv` | Fit, prediction and workflow time and memory |
| `pareto-exclusions.csv` | Excluded configurations and reasons when Pareto is requested |
| `report.json` | Input sources, comparison scope, analysis policy and omitted figures |
| `CHECKSUMS.sha256` | Output checksums |

## Select inputs and scope

After the [GCN quickstart](getting-started.md#run-gcn-and-compare), export a PNG comparison with detailed tables.

```bash
uv run nodeground report --results artifacts/quickstart \
  --output artifacts/quickstart/report-png --format png --details
```

Keep the report separate from the package files. You can reuse a completed report folder.
If rendering failed, [retry in a new or empty folder](run-models.md#generate-or-retry-a-report).

| Input | Option |
| --- | --- |
| Bundled baseline | Default |
| Local baseline package | `--baseline-package DIRECTORY` |
| HF baseline package | [`--baseline-hf REPO`](manage-results.md#download-a-package) |
| Local experiments | `--results DIRECTORY [DIRECTORY ...]` |

Pass each package once. Separate runs of the same method need distinct `--experiment` IDs, even on different datasets.
Check the scope printed in the terminal or saved in `report.json`.

- **Bundled baseline alone.** The default is Full across all datasets and both ratios. Use `--mode lite` for split index 0 only.
- **Complete packages.** The report uses the datasets, ratios and splits shared by the inputs. A Lite package limits the comparison to Lite.
- **Partial packages.** Specify `--mode`, `--datasets` and `--ratios`. Every configuration must cover your selection. Recorded failures count as attempts. Missing cells cause an error.

## Read the leaderboard

The primary score is test AUROC for binary tasks and test accuracy for multiclass tasks.
Both range from 0 to 1. Rankings depend on the datasets and configurations in this report.

| Column | Better | Meaning |
| --- | --- | --- |
| `elo_rating` | Higher | Pairwise rating with GCN Default at 1000 |
| `mean_rank` | Lower | Average position across splits and datasets |
| `mean_winrate` | Higher | Fraction of pairwise wins, with half credit for ties |
| `improvability_pct` | Lower | Percentage of remaining error removable by matching the best configuration |
| `failed_runs` | Lower | Number of runs with a status other than `ok` |
| `success_pct` | Higher | Percentage of runs recorded as `ok` |

The intervals describe variation across datasets. With a single dataset, the interval has zero width even if a ranking is unstable.
See [performance statistics](analysis-contract.md#performance-statistics) for weighting, ties and intervals.

## Distinguish observations from replacements

Even a successful run can use a replacement score for a [declared pretraining overlap](analysis-contract.md#observed-and-effective-values). Check both success and replacement rates.

| Question | Where to look |
| --- | --- |
| How often were scores or times replaced? | `performance_imputed_pct` and `cost_imputed_pct` in `leaderboard.csv` count runs. `resource_imputed_pct` counts datasets with any workflow-time replacement. |
| What happened on one run? | In `results.csv`, check `status` and compare `observed_*` with `effective_*`. |
| Why did a value change? | Read `performance_imputation_reason` and `cost_imputation_reason` alongside `performance_imputed` and `cost_imputed`. For memory, check the phase-specific reason and source. |

In Elo labels, `S` gives the success percentage and `R` the score-replacement percentage. If neither appears, the result has 100% success and 0% score replacement.
`D` and `T` identify Default and Tuned. Outlined Pareto markers indicate replacements.

## Compare time and memory

Check `workflow_cost_complete` and `workflow_cost_valid_datasets` before comparing costs.
Use similar hardware and settings. [Workflow time](timing-fields.md) includes search and final prediction, so it cannot estimate repeated-query latency.

| Field | How to read it |
| --- | --- |
| `median_workflow_seconds` | Median of dataset-level workflow times, in seconds |
| `mro_log2` and `cost_multiplier` | Lower is better. An MRO of 1 corresponds to a cost multiplier of 2× relative to the reference. |
| `pareto_eligible` and `pareto_exclusion_reason` | Whether a configuration qualifies for the Pareto plot and why it might be absent |

In `resource-summary.csv`, compare phase times in seconds and peak CUDA allocations in bytes.
`run_imputed_pct` counts affected runs and `resource_imputed_pct` counts affected datasets.
For a blank [MRO](analysis-contract.md#resource-overhead), export with `--details` and check `overhead_status` in `resource-cells.csv` for missing coverage or zero costs.

### Why GPU memory values can be blank

Check `gpu_memory_applicable`, `fit_memory_measurement_status` and `prediction_memory_measurement_status` in `results.csv`.
CPU-only phases have no CUDA measurement. A measured zero and a [known missing peak](analysis-contract.md#historical-zeros-and-blank-fields) can both appear as raw zero. The measurement status distinguishes them.

## Choose a figure

PDF is the default. Use `--format png` or `--format both` for images.

| `--figures` value | View |
| --- | --- |
| `elo` (default) | All configurations and rating intervals |
| `workflow-pareto` (default) | Improvability versus workflow-time overhead |
| `metric-ranks-binary` | Accuracy, AUROC, class-1 precision and binary cross-entropy ranks |
| `metric-ranks-multiclass` | Accuracy, macro-F1 and cross-entropy ranks |
| `subgroup-rank-matrix` | Accuracy ranks within dataset groups |
| `subgroup-rank-radar` | Primary-score ranks for selected models within groups |
| `pairwise-winrate` | Dataset win percentages |

```bash
uv run nodeground report --mode lite --output artifacts/comparison \
  --figures all --radar-models gcn2 graphpfn --details --format both
```

Use `--radar-models` to enable the radar and select models by `model_selector` from `results.csv`.
For example, `gcn` selects the baseline and `gcn@quickstart` selects GCN when the quickstart package is included.
Subgroup figures need at least two datasets in a group. Radar excludes feature alignment.
Check `report.json` for omitted figures. If a rank differs from the leaderboard, check [how each figure aggregates splits](analysis-contract.md#report-figures).

`--details` also exports numeric tables for requested radar and pairwise figures.
To compare two to four baseline configurations, start the [local leaderboard](../leaderboard/README.md#preview-locally), open **Compare** and select the configurations.
You can [verify the report files](manage-results.md#verify-saved-outputs) against `report.json`.
