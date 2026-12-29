# Run models

[Documentation](README.md) · [Custom models](custom-models.md) · [Read a report](read-reports.md)

`nodeground run` trains or adapts a model and saves a [result package](result-format.md).
For your first experiment, follow the [GCN quickstart](getting-started.md#run-gcn-and-compare).

## Choose the execution scope

For a first run, select a dataset with `--datasets cora`. Both entry points default to 51 entries and two label budgets.
[Set the Deezer path](datasets.md#deezer-europe) or use `--exclude-datasets deezer` to run the other 50.

| Entry point | Device | Splits | GCN candidates per split |
| --- | --- | --- | --- |
| `nodeground run` | CPU | Lite (index 0) | 1 |
| [Benchmark script](../scripts/README.md#run-one-model) | CUDA device 0 | Full (indices 0–4) | Up to 201 |

List built-in model IDs:

```bash
uv run nodeground methods
```

| Option | Meaning |
| --- | --- |
| `--methods` | One or more built-in model IDs |
| `--wrapper` | Custom model class; use instead of `--methods` |
| `--experiment` | Required experiment ID, separate from the model ID |
| `--output` | Required output folder |
| `--datasets` | Dataset IDs; defaults to all 51 entries |
| `--exclude-datasets` | Omit one or more IDs from the selected datasets. Available for `prepare` too. |
| `--ratios` | `10-10-80`, `50-25-25`, or both by default |
| `--mode lite` | Split index 0; the default for `run` |
| `--mode full` | Split indices 0–4 |
| `--device` | `cpu` by default, or a supported device such as `cuda:0` |
| `--report` | Create the comparison under `OUTPUT/report` after package validation |

Ratios give train/validation/test percentages.
Both modes load the full graph. Each model/dataset/ratio/index combination is a **cell**.
Cells run sequentially in separate processes.

`run` prepares missing graphs, features, partitions and checkpoints before timed execution.
To download them ahead of time, use [prepare](datasets.md#prepare-downloads).
Foundation methods also require [model-specific setup](foundation-models.md).
To reproduce a comparison, record the Git revision, locked dependencies, device, model settings and search budget.
The [benchmark script](../scripts/README.md#run-one-model) lists the budget for each model.

## Default training and search

A **candidate** is one set of settings. A **trial** records its evaluation.
`--search-budget` limits candidates per cell, including the default:

| Budget | Candidates |
| --- | --- |
| `1` | Default only |
| `201` | Default plus up to 200 sampled candidates |

Duplicates and finite search spaces can reduce the trial count.
Supervised methods save Default and, with search, Tuned results.
Foundation methods save one configuration, including any internal search.
See [stored variant IDs](result-format.md#identity-and-coverage).

Models receive training and validation labels; the evaluator keeps test labels separate.
Built-in training selects candidates and checkpoints by validation loss, then training loss to break ties.
Runs use deterministic seeds.

### Change model settings

Inspect or export GCN's defaults and search space:

```bash
uv run nodeground methods --method gcn
uv run nodeground methods --method gcn --output gcn.json
```

Edit `gcn.json`, then pass `--config gcn.json` to `run`.
Configuration files accept:

| Section | Purpose |
| --- | --- |
| `common` | Settings shared by selected models |
| `methods` | Model-specific overrides |
| `search_spaces` | Sampled candidate settings per model |

For example:

```json
{
  "common": {"predictor_max_epochs": 3, "predictor_patience": 2},
  "methods": {"gcn": {"hidden_dim": 32}},
  "search_spaces": {
    "gcn": {"predictor_max_epochs": {"kind": "choice", "values": [3]}}
  }
}
```

This changes the default hidden size and caps candidate training at three epochs.
Default changes affect the first candidate. Use `search_spaces` to constrain sampled candidates.
Model IDs must match `--methods`; unknown settings are rejected.
Choose datasets, device and budget through command options.

GVT, GraphPFN and NodePFN use `--search-budget` for internal search.
Custom models that [manage their own search](custom-models.md#record-your-own-search) use budget 1.

### Check CUDA execution

[The CUDA smoke configuration](../examples/cuda-smoke-models.json) supports GCN, SGFormer, NodeFormer, Polynormer and NAGphormer.
Use it with `--search-budget 2` and a small dataset/ratio scope.
Some PyTorch/Triton kernels need GCC or Clang; set `CC` if needed.

## Outputs and resume

| Output | Purpose |
| --- | --- |
| `results.parquet`, `trials.parquet`, `manifest.json` | Portable [result package](result-format.md) |
| `run.json` | Scope, settings and source hashes |
| `cells/` | Requests, attempt logs and completed cell records |
| `experiment.json`, `CHECKSUMS.sha256` | Execution inventory and checksums |
| `report/` | With `--report`: tables, PDF figures and report manifest |

A [complete package](result-format.md#identity-and-coverage) includes recorded failures. Check the terminal summary for failed cells and their logs, even after a successful exit.

Each completed cell is saved with a checksum. The aggregate package is refreshed after 1, 2, 4, 8 and subsequent powers of two newly completed cells, at the end of the run and on worker failure. After an interruption, resume to include any cells saved since the last export.

### Resume a run

Repeat the command with the same code, environment, inputs and settings. NodeGround checks and skips completed cells, retains previous attempts and restarts unfinished cells. Leave cell records and their checksums intact. Changes to the CLI or report renderer alone do not invalidate a run. Changes to the execution code, model, benchmark definition or settings require a new output directory.

- For recorded failures, including out-of-memory and custom model errors, add `--retry-failures`.
- If setup, downloads, imports, I/O or a built-in model stop the run, fix the error in `execution.log` and resume.
- For a different experiment, choose a new or empty folder.

### Generate or retry a report

You can add `--report` to a completed run without retraining. The report uses the validated package’s datasets, ratios and splits.
If reporting fails, the command exits with an error and preserves the package. Retry in a new or empty folder.

```bash
uv run nodeground report --results artifacts/my-run \
  --output artifacts/my-run/report-retry
```

For a partial package, [select a completed subset](read-reports.md#select-inputs-and-scope).

### Keep output folders separate

Use separate folders for packages, reports and audits; a report may live under its run folder.
Only one process may write a run folder at a time.
Its parent must be writable for the lock file. A leftover lock file alone does not mean a run is active.
On macOS/Linux, surviving cells retain the lock after the parent exits.
On Windows, stop those cells before resuming after forceful termination.
