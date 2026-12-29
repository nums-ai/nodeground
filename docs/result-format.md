# Result package format

[Documentation](README.md) · [Download, verify and share results](manage-results.md)

A package stores raw final observations, search candidates and the experiment request.
Built-in runs, custom models and the Hugging Face cache share schema **`nodeground.package.v1`**.
Reports apply the [evaluation methodology](analysis-contract.md) (`nodeground.analysis.v1`) and leave the package unchanged.

| File | Contents |
| --- | --- |
| `results.parquet` | Final observations: one row per configuration and run cell |
| `trials.parquet` | Candidate observations and selection; empty when no trials are recorded |
| `manifest.json` | Experiment ID, scope/settings, completion state, row counts and hashes |

A run cell covers one model, dataset, label ratio and split index. It can produce multiple rows, such as Default and Tuned.
Keep all three files together when copying a package or [generating a report](read-reports.md#select-inputs-and-scope).
You can pass the directory or the path to `results.parquet`. The loader requires the other two files in the same directory.
To [resume a run](run-models.md#resume-a-run), keep the entire run directory, including the execution state.
Derived reports have their own manifest.

Other execution pipelines can use `nodeground.package.write_package` and `load_package`.
[package.py](../src/nodeground/package.py) defines the columns, types and validation.

## Identity and coverage

`method` identifies a model. `experiment_id` identifies an execution.
A report can therefore compare separate runs of the same model.

| Column | Meaning |
| --- | --- |
| `experiment_id` | Execution ID, appended to local report labels |
| `method`, `display_name` | Model ID and display name |
| `family` | `supervised` or `foundation` |
| `variant` | Supervised `default`/`hp_tuned`; Foundation `canonical` |
| `dataset`, `label_ratio`, `index` | Dataset, partition ratio and split index |
| `seed` | Global preparation seed for the cell |
| `source` | `baseline` released observation, `native` built-in run or `user` custom model |
| `task_type` | `binary` or `multiclass`, when recorded |
| `status`, `failure_reason` | Outcome and available error explanation |
| `selected_trial_id` | Candidate link; null when selection is not recorded |

Final rows are unique by `(experiment_id, method, variant, label_ratio, dataset, index)`.
Trial rows are unique by `(experiment_id, method, label_ratio, dataset, index, trial_id)`.
Default and selected results may link to the same trial.

Ratios are `10-10-80` and `50-25-25`, in train–validation–test order.
Indices range from 0 to 4.
Use `nodeground methods` for built-in IDs and families.
Custom models need a new ID and declared family.
Their variants follow family and search budget, or a [declared internal search](custom-models.md#record-your-own-search).

A **complete** package records every requested configuration/cell, including failures.
Success has status `ok`; failures use `oom`, `runtime_failure`, `cuda_failure` or `timeout`.
Complete does not mean every model succeeded.
Each configuration has 102 cells in Lite or 510 in Full across all 51 entries and both ratios.

A **partial** package has unfinished cells.
Report a fully attempted subset by explicitly selecting mode, datasets and ratios; see [report scope](read-reports.md#select-inputs-and-scope).
Cache fetch/publication accepts only complete packages.

## Metrics and resources

Metric names use `{metric}_{train|validation|test}`; for example, `auroc_test`.
AUROC is the area under the receiver operating characteristic curve.
Accuracy, AUROC, F1 and precision are 0–1 fractions.
Cross-entropy losses are finite and nonnegative, with no upper bound.
Range checks apply to every recorded partition.

| Task | Metric names |
| --- | --- |
| Binary | `accuracy`, `auroc`, `class1_precision`, `binary_cross_entropy` |
| Multiclass | `accuracy`, `macro_f1`, `cross_entropy` |

Null means inapplicable or unrecorded. Zero is a recorded value.
Successful local results need finite test values for applicable metrics before reporting.

| Resource column | Unit and meaning |
| --- | --- |
| `fit_seconds`, `prediction_seconds` | Phase durations in seconds |
| `workflow_seconds` | Fit + prediction; null if either is unrecorded |
| `fit_gpu_memory_bytes`, `prediction_gpu_memory_bytes` | Peak CUDA allocated memory in bytes |
| `gpu_memory_applicable` | Whether CUDA measurements apply; false for CPU runs |
| `num_parameters` | Parameter count, when available |

Completed phase measurements remain if a later phase fails.
See [phase boundaries](timing-fields.md) and [historical memory omissions](analysis-contract.md#interpreting-gpu-memory).
Reports keep these raw observations separate from [effective scores and costs](analysis-contract.md#observed-and-effective-values).

## Candidate and shared settings

`hyperparameters_json` holds each row's candidate settings.
It is the tables' only JSON column.
Default results record the default candidate; Tuned and Foundation results record the selected one.
Each trial has a positive `trial_id`, unique within its cell, and its own settings/available metrics.

`selected` is true for the chosen trial, false for others, and null when selection is unrecorded.
`selection_metric` names the validation metric; `selection_mode` is `min` or `max`.
A non-null `selected_trial_id` must link to a trial in the same cell.
Candidate and final scores may differ because they come from separate evaluations.
Custom models can record candidates through [FitReport](custom-models.md#record-your-own-search).

The manifest stores shared settings once per model under `metadata.method_settings`.
These include fixed settings, ordered search spaces and available checkpoint identities.
Its `request` describes the experiment and `request_sha256` fingerprints that request.
You can [require an exact request match](manage-results.md#pin-and-reuse-a-cache) on download or [verify a local package](manage-results.md#verify-saved-outputs).
