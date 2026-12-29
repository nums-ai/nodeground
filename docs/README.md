# NodeGround documentation

## Getting started

[View the local leaderboard](../leaderboard/README.md#preview-locally) with Python, [export saved results](getting-started.md#export-the-baseline-without-running-models) or [run GCN on Cora](getting-started.md).

## Running experiments

| Task | Guide |
| --- | --- |
| Choose models, set a search budget or resume a run | [Run models](run-models.md) |
| Choose datasets and prepare fixed partitions | [Datasets](datasets.md) |
| Set up pretrained models | [Foundation models](foundation-models.md) |
| Evaluate your own implementation | [Custom models](custom-models.md) |
| Run baseline methods with their benchmark settings | [Benchmark script](../scripts/README.md) |

## Working with results

| Task | Guide |
| --- | --- |
| Compare experiments, read tables and export figures | [Read a report](read-reports.md) |
| Look up fields in the saved files | [Result package format](result-format.md) |
| Reuse a package, check its integrity or inspect selected trials | [Download, verify and share results](manage-results.md) |

## Benchmark methodology

| Question | Reference |
| --- | --- |
| How do failures, scores and costs affect rankings? | [Evaluation methodology](analysis-contract.md) |
| What work do fit and prediction include? | [How runtime is measured](timing-fields.md) |
| What has been checked, and what are the limits? | [Validation and limitations](validation.md) |
| Where is each part implemented? | [Source guide](../src/nodeground/README.md) |
| How do I preview or maintain the leaderboard? | [Leaderboard source](../leaderboard/README.md) |
