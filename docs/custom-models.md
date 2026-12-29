# Run your model

[Documentation](README.md) · [Run models](run-models.md) · [Result package](result-format.md)

Implement `fit` and `predict` to run your model on the benchmark.
NodeGround supplies the graph and fixed partitions, measures execution and scores predictions.
It saves the observations in a [result package](result-format.md).
Your model controls training and prediction.

## Start with a model

[examples/linear_model.py](../examples/linear_model.py) implements a feature-only classifier.
Install the [execution dependencies](getting-started.md#install) and any additional dependencies your model needs.
From the repository root, run the example and compare its results with the bundled baseline:

```bash
uv run --extra benchmark nodeground run \
  --wrapper examples/linear_model.py:LinearModel \
  --method my-linear-model --name 'My Linear Model' \
  --experiment my-linear-v1 --datasets cora --ratios 50-25-25 \
  --config examples/linear-quickstart.json --mode lite --device cpu \
  --output artifacts/my-linear-model --report
```

`--wrapper` identifies a Python file and the model class to load.
Choose a new model ID with `--method` and a display name with `--name`.
`--experiment` identifies this execution and appears in report labels.
This example uses three training epochs, a learning rate of 0.01, and split index 0 on `cora`.
Open the comparison under `artifacts/my-linear-model/report`.

## Implement fit and predict

Import the public interface from `nodeground.models`:

```python
from nodeground.models import Model, ModelData, ModelContext, FitReport, Predictions
```

Implement `fit(data, context) -> FitReport | None` to prepare state.
Implement `predict(data, context) -> Predictions` to return node logits: unnormalized class scores.
Keep fitted state on the model instance between calls.
Download additional model assets before `fit`. Shared graph and partition downloads are prepared automatically.
Downloads inside your code count toward the measured phase.
A prediction-only model can subclass `Model` and use its empty `fit` implementation.

`Model` defaults to the Supervised family.
A Foundation model declares `method_family = "foundation"`.
If you provide `--family`, it must match the class declaration.
A class without a family declaration requires `--family`.

Place local helper modules beside your model and import them normally, for example with `from helper import ...`.
NodeGround makes the model directory available during loading, construction, `fit` and `predict`.
The module is also imported when NodeGround validates the model before execution.

## Inputs and label access

Each run cell represents one dataset, label ratio and split index.
The model receives `ModelData`, which holds the graph, and `ModelContext`, which holds the execution settings and evaluation helper.

Read the PyTorch Geometric graph through `data.graph`.
NodeGround loads it on CPU during the fit phase.
Move it with `data.graph.to(context.device)` when needed.
Features, edges and masks retain the original node order.

| Field | Meaning |
| --- | --- |
| `graph.x` | Float32 features for all nodes |
| `graph.edge_index` | Bidirectional edges with self-loops |
| `graph.y` | Training and validation labels; test and other labels are `-1` |
| `graph.train_mask`, `val_mask`, `test_mask` | Boolean masks identifying the fixed partitions |
| `data.num_classes`, `context.num_classes` | Dataset class count, including classes absent from visible labels |
| `data.task_type`, `context.task_type` | `binary` or `multiclass` |
| `context.dataset`, `label_ratio`, `index` | Run cell identity |
| `context.seed`, `device` | Global run seed and requested device |
| `context.args` | Execution settings and resolved model settings |

Train with `graph.y[graph.train_mask]` and use validation labels to select settings.
The common runtime retains test labels separately and evaluates final predictions.
Use `context.num_classes` and `context.task_type` rather than inferring them from the visible labels.

Call `context.evaluate(logits=logits)` to obtain validation metrics for a candidate.
Use `partition="train"` to obtain training metrics.
The helper returns scalar metrics without exposing label arrays or test metrics.

Each cell seeds Python, NumPy and PyTorch before importing and constructing the model.
The global seed is recorded with its result.

## Prediction output

Return `Predictions(logits=logits)` with finite logits for **every node in its original order**.
The required shape is `[num_nodes, context.num_classes]`.
Logits can be a PyTorch tensor or a compatible NumPy array.
NodeGround validates the output and calculates final metrics.

A binary model with one logit `z` can produce the required two columns with:

```python
logits = torch.stack((torch.zeros_like(z), z), dim=1)
```

You can also provide class IDs in `Predictions.predictions` and a parameter count in `num_parameters`.
Logits remain required because NodeGround calculates probability-based metrics and losses from them.
Probabilities, single-column outputs and predictions for only part of the graph do not meet this contract.

If prediction runs in an external CUDA process, report its peak allocated memory through `Predictions.metadata["inference_gpu_peak_allocated_bytes"]`.
NodeGround combines that peak with the prediction measurement; it does not store the metadata dictionary as a package column.
See [timing fields](timing-fields.md) for measurement boundaries.

## Configure model settings

Configuration values become constructor keyword arguments.
Values in `methods[YOUR_MODEL_ID]` override values in `common`.

A class can declare defaults and search dimensions with `MethodSettings` from `nodeground.models.settings`.
Missing or null settings use its declared defaults.
The constructor must accept the resolved settings, which also appear in `context.args` and the saved result package.

Model settings cannot override execution controls such as seed, device, partition identity or search budget.
These controls also cannot be search dimensions.
See [configuration and search](run-models.md#default-training-and-search) for the JSON structure and override rules.

## Record your own search

If your model performs its own candidate search inside `fit`, use `--search-budget 1` and omit `search_spaces`.
Return the observed candidates and selected candidate in a `FitReport`:

```python
return FitReport(
    trials=[{
        "trial_id": 1, "status": "ok",
        "hparams": {"lr": self.lr},
        **context.evaluate(logits=candidate_logits),
    }],
    selected_trial_id=1,
)
```

Trial IDs identify candidates within a run cell.
They must be positive integers with no duplicates.
`selected_trial_id` must identify a successful candidate in the returned trials.
Returning `None` records no trials or selection.

Final scores come from the subsequent `predict` call, and phase costs come from NodeGround's execution measurements.
`FitReport.summary` stores JSON-serializable diagnostics in local cell summaries, outside the portable package tables.

The evaluation helper returns the following metric keys under `metrics`:

| Evaluation key | Package metric name |
| --- | --- |
| `acc` | `accuracy` |
| `rocauc` | `auroc` |
| `macro_f1` | `macro_f1` |
| `precision` | `class1_precision` |
| `ce_loss` | `cross_entropy` |
| `bce_loss` | `binary_cross_entropy` |

For example, `metrics["rocauc"]["val"]` becomes `auroc_validation` in `trials.parquet`.
Candidate partitions that you do not evaluate remain unrecorded.

A model that owns its search saves one configuration: `default` for Supervised or `canonical` for Foundation.
Use `--variant hp_tuned` to label a Supervised result as Tuned, with `--search-budget 1` and a recorded selected trial.
This also applies when the class declares default settings.

## Use shared training and search

Subclass `NodeClassificationMethod` when you want NodeGround to handle training, early stopping, candidate sampling and selection.
Provide `build_predictor` and a settings declaration; the shared trainer implements `fit` and `predict`.
The predictor can expose either `forward(graph, features)` or `forward(features)`.

Save this example as `shared_linear.py`:

```python
import torch
from nodeground.runtime.hparam_search import SearchDimension
from nodeground.training.node_classification import (
    NodeClassificationMethod, node_classification_settings,
)

class LinearNet(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = torch.nn.Linear(in_dim, out_dim)

    def forward(self, graph, features):
        return self.linear(features)

class SharedLinear(NodeClassificationMethod):
    settings = node_classification_settings(
        {"predictor_max_epochs": 3, "predictor_patience": 2},
        (
            SearchDimension("predictor_max_epochs", "choice", values=(3,)),
            SearchDimension("predictor_patience", "choice", values=(2,)),
        ),
    )

    def build_predictor(self, *, args, in_dim, out_dim):
        return LinearNet(in_dim, out_dim).to(args.device)
```

```bash
uv run --extra benchmark nodeground run \
  --wrapper ./shared_linear.py:SharedLinear \
  --method my-shared-linear --name 'My Shared Linear' \
  --experiment shared-linear-v1 --datasets cora --ratios 50-25-25 \
  --search-budget 2 --mode lite --device cpu --output artifacts/shared-linear
```

This example evaluates the default and one sampled candidate, each for at most three epochs.
Supervised shared training saves Default and, when the budget exceeds one, Tuned.
Foundation configurations use `canonical`.

`node_classification_settings` combines your declaration with the shared training settings.
Your defaults override shared defaults.
Your search dimensions come first, followed by shared dimensions you did not supply.
Declare each dimension once; configuration overrides apply after these defaults.

Selection callbacks, shared fit hooks and the returned `FitReport` expose training and validation metrics only.
The runtime records candidate test metrics separately for saved Default results and trial observations.

## Save, resume and compare

Add `--report` to generate a baseline comparison after the run completes.
To compare several saved packages or choose other figures, use [Read a report](read-reports.md).

Resume checks the Python sources under your model directory, including subdirectories.
Virtual environments, Git metadata and bytecode caches are excluded.
Changing a checked source rejects resume and requires a new output directory.
Keep imported source trees outside the model directory unchanged, because this source check does not cover them.
See [output and resume rules](run-models.md#outputs-and-resume).
