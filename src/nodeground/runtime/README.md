# Experiment execution

[Source guide](../README.md) · [Run models](../../../docs/run-models.md)

Each worker runs one method on one dataset, label ratio and split index.

## Execution order

Follow `execution.py` → `cell_worker.py` → `runner.py` → `serialization.py`.
Models own training and fitted state through the [shared model interface](../models/interface.py).
The runtime supplies training and validation labels while keeping test targets outside the model input.
It scores predictions and passes rows to [package.py](../package.py) for validation and storage.
A complete run re-reads the saved package. The CLI handles optional reporting outside the experiment fingerprint.

Keep scheduling and resume in `execution.py`.
Keep worker preparation in `cell_worker.py` and shared fit/predict behavior in `runner.py`.
Add model-specific behavior in [models](../models/README.md) or shared optimization in [training](../training/README.md).

`runtime/resources.py` measures each execution.
The top-level [resources.py](../resources.py) applies replacement rules and aggregates saved measurements during analysis.
See [timing fields](../../../docs/timing-fields.md) for the measurement boundaries.

## Files

| File | Responsibility |
| --- | --- |
| [execution.py](execution.py) | Validate requests, schedule cells, resume runs and assemble result packages. |
| [model_source.py](model_source.py) | Resolve registered or file-based models and their IDs, families and result variants. |
| [preflight.py](preflight.py) | Check model classes, settings and search definitions before starting workers. |
| [preparation.py](preparation.py) | Populate dataset, partition and model caches before measured execution. |
| [checks.py](checks.py) | Check local environments and dependencies using imports with a timeout. |
| [cell_worker.py](cell_worker.py) | Prepare a model cell and distinguish setup errors from recorded model failures. |
| [runner.py](runner.py) | Call fit/predict, measure phases and calculate final metrics. |
| [serialization.py](serialization.py) | Convert results, candidate observations and completed failure phases into package rows. |
| [model_data.py](model_data.py) | Load the graph on first access, hide unavailable labels and retain private evaluation targets. |
| [types.py](types.py) | Define evaluation targets and measurements kept by the runtime. |
| [metrics.py](metrics.py) | Calculate task-specific losses, prediction metrics and candidate-selection values. |
| [resources.py](resources.py) | Measure wall time and peak allocated CUDA memory around model calls. |
| [timing_schema.py](timing_schema.py) | Record fit, prediction and workflow times, including incomplete phases. |
| [hparam_search.py](hparam_search.py) | Define search dimensions, sample candidates and record trial observations. |
| [seeding.py](seeding.py) | Derive deterministic experiment, partition, training and candidate seeds. |
