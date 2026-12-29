# Data loading and dataset groups

[Source guide](../README.md) · [Dataset access guide](../../../docs/datasets.md)

This directory loads graphs and released partitions.
It also defines the dataset groups used in reports.

## Adding a graph source

Start with `load.py`, then follow the selected source loader in `backends/graph.py`.
`splits.py` prepares eligible labels and applies the released masks.
`dataset_identity.py` verifies the standardized graph before optional feature transformations.
Read `split_artifacts.py` and the [benchmark definitions](../benchmarks/README.md) for the partition-release checks.

To add a graph source, declare its layout in `catalog.py` and implement its loader in `backends/`.
Keep transformations shared by multiple sources in `preprocessing.py`.
Benchmark execution requires released partitions; the generic split helpers do not replace them.

Define dataset-group rules in `groups.py` and source-corpus families in `catalog.py`.
[dataset_metadata.py](../dataset_metadata.py) loads the fixed descriptors and assigns groups.
[reporting/dataset_groups.py](../reporting/dataset_groups.py) supplies their colors, markers and figure sections.

## TAG file checks

The benchmark extra requires PyTorch 2.6 or later. Verify both TAG files against the [lock](../benchmarks/locks/tag-files.json) before loading, including on cache hits.
The loader uses `weights_only=True` for each `.pt` file and temporarily allows the required PyG and NumPy types. A restricted load failure stops execution.
See [validation results](../../../docs/validation.md#tag-loader-equivalence).

## Files

| File | Responsibility |
| --- | --- |
| [spec.py](spec.py) | Validate the dataset ID and construct the metadata passed through a run. |
| [catalog.py](catalog.py) | Map dataset IDs to source loaders, file layouts and source metadata. |
| [load.py](load.py) | Prepare source caches, then load a graph, apply its partition, verify its identity and preprocess model inputs. |
| [backends/graph.py](backends/graph.py) | Read graphs from PyTorch Geometric, OGB, heterophilous, text-attributed and local sources. |
| [backends/common.py](backends/common.py) | Share download helpers and remove corrupt archives during loading. |
| [dataset_artifacts.py](dataset_artifacts.py) | Verify the [local Deezer file](../../../docs/datasets.md#deezer-europe), TAG inputs and pinned upstream files. |
| [dataset_identity.py](dataset_identity.py) | Check standardized features, labels and graph tensors against the benchmark lock. |
| [split_artifacts.py](split_artifacts.py) | Download, verify and load the released benchmark partitions. |
| [splits.py](splits.py) | Apply released masks and provide ratio-split helpers for non-benchmark loading. |
| [preprocessing.py](preprocessing.py) | Normalize labels and features, transform features and clean edges. |
| [groups.py](groups.py) | Define dataset-group membership, thresholds, labels and ordering. |
| [storage_paths.py](storage_paths.py) | Resolve configurable locations for dataset storage. |
