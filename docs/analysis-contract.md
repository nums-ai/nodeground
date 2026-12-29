# Evaluation methodology

[Documentation](README.md) · [Read a report](read-reports.md) · [How runtime is measured](timing-fields.md)

NodeGround compares saved observations under [`nodeground.analysis.v1`](../src/nodeground/reference/analysis-v1.json).
The same rules determine the scores and costs in tables and figures. The [raw package](result-format.md) stays unchanged.
See [validation and limitations](validation.md) for checks against the published results.

## Comparison scope

The 21 baseline methods yield **36 configurations**. Each of the 15 Supervised methods has Default and Tuned variants.
Each of the six Foundation methods has one configuration.
The baseline covers 51 dataset entries, two training-label budgets (10% and 50%) and five split indices (0–4).
Some entries share a [source corpus](datasets.md#model-inputs). Each dataset entry has equal weight.

| Mode | Indices | Result rows across both budgets |
| --- | --- | ---: |
| Full | 0–4 | 18,360 |
| Lite | 0 | 3,672 |

Each label budget has a separate comparison. Every configuration must cover the [selected datasets and indices](read-reports.md#select-inputs-and-scope).
Recorded failures count as attempts. A missing run prevents a comparison over that scope.

## Observed and effective values

A failed run may have no score or only a completed fit phase.
Analysis replaces its scores and costs with **GCN Default on the same dataset, label ratio and split index**.
The same rule applies to GVT and GraphAny on `ogbn_arxiv`, due to pretraining overlap.
These values come from the matching GCN run. They cannot tell you how long the failed model would have taken.
The baseline-imputation approach is inspired by [TabArena](https://arxiv.org/abs/2506.16791).

| Report fields | Meaning |
| --- | --- |
| `observed_*` | Original measurements, including missing values and zeros |
| `effective_*` | Values used in analysis after declared replacements and applicability checks |

For example, a failed run can have a missing `observed_primary_score` and a GCN-derived `effective_primary_score`.
The original failure remains in the success-rate calculation.

| Measurement | Replacement rule |
| --- | --- |
| Performance | Replace metric fields together for failures and declared pretraining overlap |
| Time | Replace fit and prediction together for those cases; sum the effective pair for workflow time |
| CUDA memory | Replace each applicable phase peak for those cases; also replace known historical omitted fit peaks |

Successful records need valid task metrics, times and applicable CUDA peaks, subject to the documented historical omissions.
NodeGround rejects invalid successful records. CPU-only phases receive no CUDA replacement.
[Report fields](read-reports.md#distinguish-observations-from-replacements) identify replacements, reasons and sources.

## Performance statistics

The primary score is **test AUROC for binary classification** and **test accuracy for multiclass classification**.
AUROC is the area under the receiver operating characteristic curve.
Both scores use a 0–1 scale.
All four statistics use effective scores.

| Statistic | Calculation | Better |
| --- | --- | --- |
| Average rank | Rank each dataset/index, sharing tied positions; average indices, then datasets | Lower |
| Win rate | Average pairwise outcomes over indices and datasets; win = 1, tie = 0.5 | Higher |
| Elo | Bradley–Terry fit to pairwise outcomes with equal dataset weight; GCN Default = 1000 | Higher |
| Improvability | Fraction of remaining error removable by matching the best configuration | Lower |

For score `s` and best score `b` in the same dataset/index:

**`Improvability (%) = 100 × (b − s) / (1 − s)`**

It is zero when already best or `1 − s ≤ 1e-12`.
Values are averaged over indices, then datasets.

Elo and improvability use 95% bootstrap intervals.
Each round resamples datasets with replacement and recalculates the statistic.
Elo uses 200 rounds; improvability uses 100.
Both use seed 0 and the 2.5th/97.5th percentiles.
Lite intervals use only index 0.
All four statistics depend on the configurations included in the comparison.

## Resource aggregation

Time is in seconds. CUDA allocated peaks are in bytes.
[Measurement boundaries](timing-fields.md) vary by method. Tuned fit includes the search.

| Workflow cost | Per-run calculation |
| --- | --- |
| Time | Effective fit + effective prediction; the sum must be positive |
| Memory | Maximum effective peak across CUDA-using phases; every applicable phase must have a usable measurement |

For each dataset/label ratio, take the median over all selected indices.
Every selected index is required for that resource.
When every selected dataset has a valid cost, `median_dataset_cost` and `median_workflow_seconds` give the median of the dataset medians. Otherwise they stay blank.
If prediction fails, `observed_fit_seconds` retains the completed fit time and the effective pair follows the replacement rule.

### Resource overhead

Overhead compares each configuration's dataset median with the lowest eligible median in a **fixed pool of 32 baseline configurations**.
LINKX and FAGCN Default/Tuned variants are compared but excluded from the pool, so they do not change its minima.
User models also leave the pool unchanged.
Its identifier is `nodeground.resources.reference32.v1`.

Every resource-eligible reference configuration needs complete effective measurements for the selected indices.
Declared replacements count toward coverage. NodeGround keeps the same reference pool for every model.
MRO requires positive costs and reference minima across the entire selection. With incomplete coverage, MRO stays blank.
Individual observations and complete dataset costs remain available.

For dataset `d`, configuration cost `c_d` and reference minimum `r_d`:

**`MRO = mean over selected datasets of log2(c_d / r_d)`**

The leaderboard stores this as `mro_log2`. Lower is better.
The `cost_multiplier` column gives the geometric mean cost ratio, `2 ** mro_log2`.
Values of −1, 0 and 1 on the log scale correspond to 0.5×, 1× and 2× the reference cost.

The frozen baseline declares hardware cohort `h200-nodeground-2026`.
That name does not specify CPU model, GPU count per fit, driver or thread count.
Costs are not normalized across hardware. Match hardware and settings for new comparisons.

## Interpreting GPU memory

CUDA peaks measure [allocated tensor memory](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html), not total device usage.
Supervised fit peaks include activations, gradients and optimizer state.
Frozen inference peaks depend on context, batching and attention implementation.
Smaller batches and [memory-efficient attention](https://arxiv.org/abs/2205.14135) can reduce them.

Compare peaks only with matched workloads, hardware, precision and training settings.
We retain these measurements for transparency.
**The paper does not use them for direct comparisons of memory efficiency.**

### Historical zeros and blank fields

Some frozen GraphPFN/G2T-FM fit peaks are zero because measurement omitted the inference subprocess.
For these verified release records, analysis preserves the raw zero and `measurement_unavailable` status.
It flags the replacement and uses the matched GCN fit peak as the effective value.
This exception applies only to those records in the frozen release.

Valid measured zeros stay zero.
A dataset median of zero makes the logarithm undefined for that configuration.
A zero reference minimum or incomplete eligible reference pool makes overhead undefined for every configuration on that dataset and ratio.
If any selected dataset has undefined overhead, aggregate `mro_log2` stays blank.
CUDA fields are blank for CPU-only phases, including GraphAny fit.
Those phases are excluded from workflow memory.

## Report figures

Elo includes all configurations under the performance replacement policy.
Pareto compares **improvability with workflow-time MRO**.
A point needs complete comparable effective workflow costs across the selected scope.
Recorded failures can qualify after declared replacements; success and replacement rates stay visible.
The leaderboard and `report.json` record exclusions and reasons.
If no point qualifies, the report omits Pareto and records why.

The other figures use Tuned when available, otherwise Default, plus each Foundation configuration.
They average scores across indices before comparison.
Leaderboard ranks and win rates compare indices first, so their values can differ.

| Figure | Comparison |
| --- | --- |
| Metric ranks | Ranks for each test metric; lower loss is better |
| Subgroup matrix | Accuracy ranks within dataset groups |
| Subgroup radar | Primary-score ranks within groups |
| Pairwise win rate | Dataset win percentages from index-mean primary scores, on a 0–100% scale |

See [figure selection](read-reports.md#choose-a-figure) for export options.
