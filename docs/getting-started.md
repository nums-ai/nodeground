# Getting started

[Documentation](README.md)

To browse saved results, [start the local leaderboard](../leaderboard/README.md#preview-locally) from a NodeGround checkout. It needs only Python.
For CSV exports or model runs, follow the installation steps below.

## Install

Use **Python 3.11 or 3.12** and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run the examples from the repository root.

```bash
git clone https://github.com/nums-ai/nodeground.git
cd nodeground
uv sync --locked --python 3.12
```

The examples use `uv run` to add dependencies as needed. Use `--extra benchmark` for training and `--extra hub` for Hugging Face packages.
With pip, install `.[benchmark]` and run `nodeground` directly.
[Foundation models](foundation-models.md) may require separate environments.

## Export the baseline without running models

```bash
uv run nodeground report --mode lite --output artifacts/baseline
```

The export works offline and can take several minutes. Open `artifacts/baseline/leaderboard.csv` ([column guide](read-reports.md#read-the-leaderboard)) or the PDFs in each ratio folder.
Lite uses split 0. To match the local leaderboard defaults, export with `--mode full` and select `50-25-25` (five splits, 50% training labels).

## Run GCN and compare

This CPU run uses one Cora split with 50% training, 25% validation and 25% test labels.
The first run [downloads the graph and fixed partitions](datasets.md#prepare-downloads) before timing starts. For private sources, [authenticate with Hugging Face](datasets.md#prepare-downloads) before running the command.

```bash
uv run --extra benchmark nodeground run --methods gcn \
  --experiment quickstart --datasets cora --ratios 50-25-25 --mode lite \
  --search-budget 2 --config examples/quickstart.json --device cpu \
  --output artifacts/quickstart --report
```

Open `artifacts/quickstart/report/leaderboard.csv` and filter `model_selector` to `gcn@quickstart`.
Both Default and Tuned should show `success_pct` of 100.

> This example checks that training and reporting work. It tries up to two candidates for [three epochs each](../examples/quickstart.json).
> Accuracy may be low and Elo can be extreme on a single split. Use the full benchmark to compare performance.

## Resume or rebuild the report

Repeat the same command to [resume an interrupted run](run-models.md#resume-a-run).
If only report generation failed, the package is safe. [Rebuild the report](read-reports.md#select-inputs-and-scope) in a new or empty folder without retraining.

## Next steps

- [Run models](run-models.md): choose settings, search budgets and datasets.
- [Custom models](custom-models.md): evaluate your own implementation.
- [Verify the saved files](manage-results.md#verify-saved-outputs) or [share the package on Hugging Face](manage-results.md#publish-a-completed-package).
