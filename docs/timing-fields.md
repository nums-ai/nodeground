# How runtime is measured

[Documentation](README.md) · [Result package format](result-format.md) · [Resource aggregation](analysis-contract.md#resource-aggregation)

NodeGround measures wall-clock seconds for a complete benchmark workflow, from fitting or selecting settings through final prediction.
Use these times to compare workflows on similar hardware. Repeated queries to an already loaded model require a separate latency measurement.

| Field | Meaning |
| --- | --- |
| `fit_seconds` | Training, settings selection or frozen-model preparation |
| `prediction_seconds` | Final prediction phase |
| `workflow_seconds` | Fit + prediction; null if either time is unknown |

NodeGround [downloads graphs, features, fixed partitions and built-in checkpoints](datasets.md#prepare-downloads) before timing starts.
Cached loading, verification, preprocessing, model construction and checkpoint loading count toward their phase.
Search and internal metric calculation also count.
Runner-side final metrics and result writing are outside the timers.
CUDA operations synchronize at phase boundaries.

## Built-in Supervised models

Default measures one candidate. Tuned includes every candidate evaluated during the search.

| Configuration | Fit | Prediction |
| --- | --- | --- |
| Default | Train the default candidate and validate each epoch | Evaluate it, including final metrics |
| Tuned | Entire search, including setup and candidate evaluations | Predict separately with the selected weights |

## Built-in Foundation models

Foundation methods reuse pretrained components, but perform different downstream work.
GVT and Node4All keep encoders frozen and train predictors.
GraphAny solves a label-conditioned linear system.
NodePFN, GraphPFN and G2T-FM condition on labeled examples without updating pretrained weights: in-context learning (ICL).

| Model | Fit | Prediction |
| --- | --- | --- |
| GraphAny | Load graph/checkpoint; build channels, solve least squares and cache logits/distances | Restore fusion weights and combine cached outputs |
| GVT | Load graph/encoder; encode depth candidates; train and select a predictor | Reload encoder, rebuild adjacency/embeddings and restore predictor |
| Node4All | Load graph/encoder; encode features; train and validate a predictor | Reload encoder, recompute embeddings and restore predictor |
| NodePFN | Load data/source/checkpoint; try preprocessing and inference settings; select by validation loss | Recreate selected preprocessing/contexts and infer again |
| GraphPFN | Load data/source/checkpoint; try PCA settings; run ICL and select by validation loss | Reload model and repeat selected preprocessing/inference |
| G2T-FM | Load data/source/checkpoint; prepare official inputs; evaluate one ICL setting | Repeat preparation, model loading and inference |

NodePFN's classifier-level `fit` stores the labeled context. The benchmark's fit phase also includes inference to choose settings.
For NodePFN, GraphPFN and G2T-FM, inference runs again during prediction.
Repeated loading, graph preparation and embedding construction can dominate workflow cost.
See [Foundation model setup](foundation-models.md) for settings such as error-correcting output codes (ECOC).

## Custom models

For `run --wrapper`, fit includes shared graph/feature loading, partition verification, preprocessing, construction and `model.fit(data, context)`.
Even an empty model-level fit has a loading cost.
Fetch custom assets before fit. NodeGround prepares shared datasets, but cannot prepare arbitrary downloads in custom code.

Prediction measures `model.predict(data, context)`.
Output validation and final metrics follow the timer.
Model-side device transfers count toward their phase.
Models based on `NodeClassificationMethod` use the shared Supervised procedure above.
See [the model interface](custom-models.md).

## Incomplete phases

Recorded zero stays zero. Unknown time stays null.
If prediction fails, the completed fit time and applicable fit peak remain recorded.
Selected prediction and workflow times remain null.
Completed Default observations and candidate records remain separate from a failed final prediction.
Invalid custom logits retain measured costs but have null final metrics.
An unexpected error can stop a cell before recording a result; the run stays partial and can be [resumed](run-models.md#outputs-and-resume).

Reports retain raw times as `observed_*`. See [how failures affect the comparison](analysis-contract.md#observed-and-effective-values) for the corresponding `effective_*` values.
