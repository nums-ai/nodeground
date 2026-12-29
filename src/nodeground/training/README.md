# Shared model training

[Source guide](../README.md) · [Training and search guide](../../../docs/run-models.md#default-training-and-search)

`node_classification/` provides shared optimization, early stopping and candidate selection.
Built-in and custom predictors reuse it through `NodeClassificationMethod`.

## Candidate selection

Read [method.py](node_classification/method.py) for predictor hooks.
Then follow [fit.py](node_classification/fit.py) for training/selection and [hparams.py](node_classification/hparams.py) for candidate sampling.
The trainer learns from training labels and uses validation loss for early stopping and candidate selection.
The selected predictor is retained for the final prediction call.
See the [Supervised implementations](../models/supervised/) for examples or the [custom-model guide](../../../docs/custom-models.md#use-shared-training-and-search) to reuse the trainer.

Keep model architectures in `models/` and shared optimization or candidate selection here.
[runtime/metrics.py](../runtime/metrics.py) defines evaluation metrics, while [runtime/resources.py](../runtime/resources.py) measures execution time and CUDA memory.

## Settings and seeds

[settings.py](node_classification/settings.py) merges [shared defaults](node_classification/constants.py) with model overrides while preserving search order.
[seeding.py](node_classification/seeding.py) derives split, training and search seeds for each cell.
