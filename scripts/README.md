# Run the benchmark

[`run_baseline.sh`](run_baseline.sh) runs the benchmark with its fixed partitions and search budgets.
For a first CPU run, use the [GCN quickstart](../docs/getting-started.md#run-gcn-and-compare). To inspect existing results, [export the baseline](../docs/getting-started.md#export-the-baseline-without-running-models).

Run from the repository root with Bash, `jq` and [uv](../docs/getting-started.md#install). Complete any [model-specific setup](../docs/foundation-models.md) first.
The script downloads assets before timing. To [prepare them in advance](../docs/datasets.md#prepare-downloads), match the dataset, model, device and configuration.

## Run one model

Choose a model ID from `uv run nodeground methods`, such as `gcn`, `nodepfn` or `g2tfm`.
The script defaults to CUDA device 0, all five splits and the model’s search budget. For one CPU split, use the [GCN quickstart](../docs/getting-started.md#run-gcn-and-compare). Preview the full scope with `--dry-run` first.

```bash
bash scripts/run_baseline.sh --method gcn --output artifacts/gcn --dry-run
bash scripts/run_baseline.sh --method gcn --device cuda:0 --smoke --output artifacts/gcn-smoke --report
bash scripts/run_baseline.sh --method gcn --device cuda:0 --output artifacts/gcn-full
```

By default, the script uses all 51 datasets, both label ratios and split indices 0–4.
The full set requires a [local Deezer file](../docs/datasets.md#deezer-europe). Pass `--exclude-datasets deezer` to run the other 50 entries.
Use `--datasets`, `--ratios` or `--mode lite` to select a subset.
Lite uses index 0 while retaining the full graph.

[benchmark.json](benchmark.json) defines the dataset scope and candidate budgets.
Model defaults and search spaces come from the code; inspect them with `uv run nodeground methods --method gcn`.
Each budget includes the default candidate:

| Methods | Full candidate budget, including Default |
| --- | --- |
| 15 Supervised methods | 201: Default + up to 200 sampled candidates |
| NodePFN | 201; preprocessing/ensemble search |
| GVT | 8; Default depth 8, then depths 1–7 |
| GraphPFN | 2; principal component analysis (PCA) with 64 components, then no PCA |
| GraphAny, Node4All, G2T-FM | 1 |

Duplicate draws and finite search spaces can reduce the number of recorded trials.
Runs use the released [graphs and HF partitions](../docs/datasets.md) and deterministic seeds.
Models receive training and validation labels; the shared evaluator retains test labels.

## Check setup before running

`--smoke` runs a small scope to check setup, execution and result saving.
It defaults to Texas, 50/25/25 train/validation/test labels and split index 0.
It caps the candidate budget at two and predictor training at three epochs.
NodePFN uses one ensemble member, and Node4All's feature-chunk budget is 32,768 node-feature entries.
The script rejects a smoke run if any result failed.
These shortened settings are for an execution check; use a separate output directory for the full benchmark.

Use `--config local.json` for [settings overrides](../docs/run-models.md#default-training-and-search), including checkpoint, source and Python paths.
The file accepts `common`, `methods` and `search_spaces` sections.
Smoke limits apply after these overrides; add `--dry-run` to inspect the resulting configuration and commands.

Some CUDA kernels require a C compiler on `PATH` or via `CC`.
For GraphPFN and G2T-FM, leave the external `DEVICE` setting as `auto` to follow `--device`.

## Generate the complete result package

```bash
bash scripts/run_baseline.sh --method all --device cuda:0 --experiment full-benchmark \
  --output artifacts/full-benchmark
```

This runs all 21 methods sequentially into one [result package](../docs/result-format.md).
Its three portable files use the same format as the HF `v1` result package.
The complete scope produces **18,360 final rows**: 36 configurations × 51 datasets × two ratios × five indices.

`--method all` sets a shared ceiling of 201 candidates per cell.
Finite search spaces and methods without search retain the counts listed above.
A single-method run uses that model's listed budget.

Keep `results.parquet`, `trials.parquet` and `manifest.json` together for sharing. Retain the [execution files](../docs/run-models.md#outputs-and-resume) locally to resume.

The script verifies package integrity and coverage of the requested scope.
Recorded model failures count toward coverage, so inspect the status summary to check which runs succeeded.
Repeat the same command with the same output directory to resume; add `--retry-failures` to rerun failed cells.
Keep individual-model and combined runs in separate output directories.

## Compare and reuse

Add `--report` to compare the saved package with the baseline under `OUTPUT/report`.
The script validates the package first. With `--smoke`, every recorded result must also pass.
To compare several packages or choose other figures, run:

```bash
uv run nodeground report --results artifacts/gcn-full artifacts/my-model \
  --output artifacts/comparison --format png
```

See [Read a report](../docs/read-reports.md) for scope and figure options.
Publication is a separate [cache command](../docs/manage-results.md#publish-a-completed-package). The script does not upload results.

Keep the same Git checkout and locked environment for repeat runs.
New results record the settings used by the execution.
Timing depends on hardware and the work performed in each phase; see [Timing fields](../docs/timing-fields.md).
