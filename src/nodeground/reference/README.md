# Bundled analysis inputs

[Source guide](../README.md) · [Audit the released baseline](../../../docs/manage-results.md#audit-the-released-baseline)

This directory holds frozen results, dataset descriptors and analysis policies.
Use the [manifest](manifest.json) for the current download revisions and checksums.
Download the package from the `v1` tag. The protocol records the original experiment ID and source revision.
Reports use `nodeground.analysis.v1`; the package format remains `nodeground.package.v1`.
Analysis-v1 defines matched GCN score/cost replacements. Raw observations and original measurement statuses remain unchanged.
See [comparison calculations](../../../docs/analysis-contract.md) for the policy.

## Reusing results and statistics

The [Creative Commons Attribution 4.0 International license](CC-BY-4.0.txt) (CC BY 4.0) applies to the following four files in this directory.

- [results.parquet](results.parquet)
- [dataset_statistics.csv](dataset_statistics.csv)
- [graph_structure_statistics.csv](graph_structure_statistics.csv)
- [alignment_statistics.csv](alignment_statistics.csv)

When sharing these files or adaptations, credit NodeGround, link to the source and license, and indicate any changes.
You can use this credit for the original files.

> [NodeGround v1 benchmark results and statistics](https://github.com/nums-ai/nodeground/tree/main/src/nodeground/reference), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
> These results and statistics include information from [ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv), available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).

This grant excludes source datasets, split files, model weights, candidate trials and user-generated runs.
See [manifest.json](manifest.json) for the exact revisions and file hashes.

## Read or use

Read `manifest.json` for the inputs and hashes.
Read `protocol.json` for the frozen scope, then `analysis-v1.json` for current analysis rules.
[results.py](../results.py) prepares result rows, [protocol.py](../protocol.py) loads the policies, and [dataset_metadata.py](../dataset_metadata.py) loads descriptors.
[integrity.py](../integrity.py) checks bundled input hashes and records report output hashes.

Use [cache.py](../cache.py) to fetch the complete package, including candidate trials.
Graph data and fixed partitions are loaded separately through [data](../data/README.md).
New runs write packages to their chosen output directories.
Keep calculated summaries in analysis and reporting code so these bundled inputs remain unchanged.

## Files

| File | Responsibility |
| --- | --- |
| [results.parquet](results.parquet) | Supply the same final-result table as the Hugging Face baseline package. |
| [protocol.json](protocol.json) | Preserve the original computational scope, configurations and fixed resource reference. |
| [analysis-v1.json](analysis-v1.json) | Define current matched GCN score/cost replacements, their provenance and effective coverage. |
| [dataset_statistics.csv](dataset_statistics.csv) | Describe dataset sizes, feature and class counts, imbalance and categories. |
| [graph_structure_statistics.csv](graph_structure_statistics.csv) | Describe graph structure, including degree and homophily. |
| [alignment_statistics.csv](alignment_statistics.csv) | Describe feature sparsity, representation and alignment with labels. |
| [manifest.json](manifest.json) | Record result and descriptor source revisions and file hashes. |
