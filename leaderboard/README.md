# NodeGround leaderboard

[Open the leaderboard](https://nums-ai.github.io/nodeground/) to compare 36 configurations of 21 methods across 51 dataset entries using the saved results in this repository.

## Preview locally

From the NodeGround repository root, run the following command with Python 3.11 or 3.12.

```bash
python3 leaderboard/tools/pages.py --preview
```

Open [the local leaderboard](http://127.0.0.1:9476/leaderboard/) and keep the terminal open.
The server listens on `127.0.0.1` and serves a temporary copy of the verified files.
No extra Python packages, Hugging Face login or model downloads are required.

- To use a different port, append `--port 9477` and open the address printed in the terminal.
- If the checkout is on a remote machine, run `ssh -N -L 9476:127.0.0.1:9476 user@host` on your computer. Replace `user@host` with your SSH destination, then open the local address above.
- Press Ctrl+C to stop the server. Restart it after editing the files.

## Explore

- **Leaderboard** opens on Full (five splits) with 50% training labels. Switch to Lite for split 0. Download rankings as CSV or charts as SVG.
- **Datasets** shows the graph properties and scores for one dataset.
- **Compare** shows pairwise wins, subgroup ranks and per-dataset results for two to four configurations.
- **Run models** explains how to run GCN on Cora and compare it locally.

## Choose a comparison

**Training labels** selects a 10/10/80 or 50/25/25 train/validation/test split. **Both** weights the two budgets equally within each dataset, then weights dataset entries equally.
Default and Tuned apply to supervised models. Each foundation model has one configuration.

| Metric | Applicable tasks | Better direction |
| --- | --- | --- |
| Primary score | AUROC for binary; accuracy for multiclass | Higher |
| Accuracy | Binary and multiclass | Higher |
| AUROC, class-1 precision | Binary | Higher |
| Macro F1 | Multiclass | Higher |
| Cross-entropy | Multiclass | Lower |
| Binary cross-entropy | Binary | Lower |

**All tasks** includes only datasets compatible with the metric. The primary score averages AUROC and accuracy across different tasks.
Higher Elo and win rate are better. Lower rank and improvability are better.

Improvability is the fraction of the gap to a perfect score that could be closed
by matching the best configuration. It is unavailable for loss metrics.

The Performance view groups Default and Tuned bars by model. Hover over a
bar for the exact value. The small bars beside Elo in Rankings show relative
position between the lowest and highest Elo in the current evaluation scope.
Model filters keep that scale fixed. Whiskers show recorded 95%
confidence intervals for primary-score, single-budget views. Other views show
point estimates.

The Pareto frontier minimizes selected-phase time and follows the selected
performance statistic's direction. Filters change visibility while the full
comparison population stays fixed. Hover or focus a marker for exact values.

## Read the results

**Effective scores** apply NodeGround's documented GCN Default replacement
policy. Dataset details also show observed scores, observation coverage and
replacement percentages. Choosing another metric retains that same policy.

**Time MRO** is the equal-dataset mean of `log2(cost / reference cost)`, using
NodeGround's fixed 32-configuration reference pool. Both normalizes each
graph–budget condition separately and weights those conditions equally.
Lower is better. Raw median seconds describe the recorded hardware. Missing
or inapplicable values appear as `—`; recorded zeros remain zero.

The **win-rate matrix** reads across rows: each cell shows how often the row
model beats the column model. Exact ties count as half a win. Comparisons weight
indices equally within each graph and graphs equally; lower losses count as wins.

The **subgroup radar** ranks graph–budget mean scores against all 36
configurations, then averages ranks within seven graph-property dimensions.
Rank 1 is best and appears outward. Groups with fewer than two graphs are
omitted. Its rank-of-mean calculation can differ from the cards' mean of
per-index ranks. Selecting models changes the displayed lines, not that pool.

## Source

The app displays cached [NodeGround analysis](../docs/analysis-contract.md)
from the pinned [results package](https://huggingface.co/datasets/nums-ai/nodeground/tree/13b643eb214fbd8f8a78ded717068e22d1650eec/experiment_results/v1).
It does not execute models or calculate statistical rankings in the browser.
Snapshot metadata records source revisions, input hashes and analysis provenance.

For definitions, see [Timing fields](../docs/timing-fields.md)
and [Report interpretation](../docs/read-reports.md).
The header links to the [paper](https://arxiv.org/abs/2609.39673); **Cite NodeGround**
near the footer provides its citation and BibTeX.

## Maintenance

See the [maintenance guide](docs/maintenance.md) for cache exports and local validation.

See [reuse and attribution](../src/nodeground/reference/README.md#reusing-results-and-statistics) for the results and statistics.
The website code is Apache-2.0 licensed. Graph datasets and model checkpoints
retain their upstream licenses, described in the NodeGround documentation.
