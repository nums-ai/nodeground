# Model interfaces and implementations

[Source guide](../README.md) · [Connect your model](../../../docs/custom-models.md)

Built-in and custom models share `fit` and `predict`.
Models own their architecture and fitted state. The [runtime](../runtime/README.md) supplies inputs and records measurements.

## Implementing a model

Start with `interface.py` to understand the data passed to a model and the outputs it returns.
`ModelData` exposes the graph with training and validation labels visible.
`ModelContext` supplies execution settings and evaluation of those visible partitions.
`FitReport` carries candidate records and the selected configuration; `Predictions` carries logits for all nodes.

Next, find the model ID in `registry.py` and read its implementation and family settings.
Registered IDs match their module names except `graphany_arxiv`, implemented in [foundation/graphany.py](foundation/graphany.py).
To register a model, add its identity in `registry.py`.
Declare defaults, options and search dimensions in its family settings.
To connect a model without changing the registry, follow the [custom-model guide](../../../docs/custom-models.md).

Keep architecture and model-specific adaptation here.
Reuse [training](../training/README.md) for shared optimization and search, and place external process clients in [integrations](../integrations/README.md).
Runtime owns cell scheduling and package serialization.

## Implementation details

- [Supervised layers](supervised/layers.py) provide shared normalization and projections.
- Foundation models use [adaptation](foundation/adaptation.py) for downstream training, [assets](foundation/assets.py) and the [checkpoint cache](foundation/checkpoint_cache.py) for setup, and [external helpers](foundation/external.py) for subprocesses.
- Check [model licenses](licenses/) before distributing code.
