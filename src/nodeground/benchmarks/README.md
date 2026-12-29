# Benchmark definitions

[Source guide](../README.md) · [Datasets and partitions](../../../docs/datasets.md)

The definition selects datasets and train/validation/test partitions.
The lock records the matching graph content and source loaders.

## Checking dataset identity

Start with `v1.json` for the execution scope, then inspect `locks/v1.lock.json` for the source identities.
[data/split_artifacts.py](../data/split_artifacts.py) downloads the pinned Hugging Face partition release and checks it against these files.
Downloaded partitions are cached outside the installed package.
[data/dataset_identity.py](../data/dataset_identity.py) checks loaded graph content before configured model input transformations.

Add graph-loading behavior in [data](../data/README.md).
Benchmark execution requires released partitions that match the definition and lock.

Saved-result analysis uses [analysis-v1.json](../reference/analysis-v1.json), loaded by [protocol.py](../protocol.py).
The original [computational protocol](../reference/protocol.json) retains the frozen scope and reference pool.
See [how comparisons are calculated](../../../docs/analysis-contract.md) for its scope and policies.

## Files

| File | Responsibility |
| --- | --- |
| [v1.json](v1.json) | Define dataset IDs, split indices, label regimes, named views and the failure policy. |
| [locks/v1.lock.json](locks/v1.lock.json) | Record the definition, dataset metadata and fingerprints of graph content and source loaders. |
| [locks/tag-files.json](locks/tag-files.json) | Pin the 22 upstream TAG files for verification before parsing. The standardized graphs must also match the v1 lock. |
