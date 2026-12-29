# Datasets and access

[Documentation](README.md) · [Run models](run-models.md)

The [catalog](#dataset-catalog) lists 51 entries from 41 source families, including [different views of the same graph](validation.md#source-family-weighting-sensitivity).
Each training budget (`10-10-80` or `50-25-25`) has five fixed train/validation/test splits.
Lite uses split 0 and Full uses all five. Both load the full graph.

## Prepare downloads

Reports read saved results and do not need graph downloads.
For model execution, install the [benchmark dependencies](getting-started.md#install).
Private or gated Hugging Face sources require an authorized account: set `HF_TOKEN` or run `uv run --extra hub hf auth login`.

`run` downloads required files before timing. To fetch them in advance:

```bash
uv run --extra benchmark nodeground prepare --datasets cora texas
```

Preparation verifies all 102 partition files. During a run, each worker checks the selected dataset and each load verifies the requested partition file.
Omit `--datasets` to prepare all 51 entries after [setting up Deezer](#deezer-europe).
Add `--methods` to prepare built-in Foundation checkpoints:

```bash
uv run --extra benchmark nodeground prepare --datasets cora --methods gvt
```

Install the [model-specific environment](foundation-models.md) first.
Use the same `--config` and `--device` as the planned run.
Preparation does not train or predict.
Loading cached files, checking partitions and preprocessing remain inside fit; see [timing fields](timing-fields.md).

## Cache location

New installations use `~/.cache/nodeground`. If only the older `~/.cache/nodeground-public` directory exists, NodeGround keeps using it.
To use another disk:

```bash
export NODEGROUND_CACHE_DIR=/path/to/writable/nodeground-cache
```

Keep the cache directory to reuse downloads.
Fixed partitions are stored in its `huggingface/` subdirectory.
Dependency libraries may also use their own caches.

## Sources and verification

Graphs, features and partitions come from these sources:

| Data | Source |
| --- | --- |
| Most graphs | Upstream sources through PyTorch Geometric, the Open Graph Benchmark (OGB) or the heterophilous-data loader |
| `deezer` | [Local PyG NPZ](#deezer-europe), verified by size and SHA-256 |
| `lastfm_asia` | [Stanford SNAP LastFM Asia](https://snap.stanford.edu/data/feather-lastfm-social.html) ZIP, downloaded directly from SNAP |
| `facebook_large` | Pinned MUSAE source files with size and SHA-256 checks |
| `tag_*` | Graphs and text embeddings from a [pinned Graph-COM release](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05) |
| Train/validation/test partitions | [`v1` in `nums-ai/nodeground`](https://huggingface.co/datasets/nums-ai/nodeground/tree/13b643eb214fbd8f8a78ded717068e22d1650eec/splits/v1), pinned to its released commit |

**LastFM Asia.** The [historical PyG loader](https://github.com/pyg-team/pytorch_geometric/blob/2.6.1/torch_geometric/datasets/lastfm_asia.py) uses a 128-dimensional representation. Its `graphmining.ai` download endpoint was unreachable in December 2026.
NodeGround v1 uses 7,842 binary features per node. The loader verifies the SNAP files against the v1 checksums and reads fixed partitions from Hugging Face.
When comparing results, check which feature representation each study used.

Access and license terms vary by provider. For the 11 TAG entries, NodeGround verifies [pinned files](../src/nodeground/benchmarks/locks/tag-files.json) on every load.
Run `prepare` to replace a missing or corrupt file. Offline loading rejects invalid caches.
See the [TAG validation results](validation.md#tag-loader-equivalence) for the comparison with v1.

NodeGround checks released partitions against the benchmark definition and source lock.
It also checks the loaded graph's standardized features, labels and edge tensors, including bidirectional edges and self-loops.
This check runs before configured feature transformations or model-specific edge settings.
A mismatch stops execution. Benchmark runs never generate replacement partitions.

## Deezer Europe

NodeGround v1 uses the historical 128-feature `deezer_europe.npz` (28,281 nodes, 92,752 undirected edges).
NodeGround [does not redistribute this file](../THIRD_PARTY_NOTICES.md#results-datasets-and-weights).

If you already have a copy, look for `raw/deezer_europe.npz` under the root you passed to PyG.
Set the variable in the shell where you run `prepare` or `run`:

```bash
export NODEGROUND_DEEZER_NPZ="/absolute/path/to/raw/deezer_europe.npz"
uv run --extra benchmark nodeground prepare --datasets deezer
```

NodeGround checks the file size (17,674,940 bytes) and SHA-256
(`778fa1dcc4296556097735c6bc4ee4af9e93c209a8b76695e8af570b34d71abb`) before loading.
Without this file, pass `--exclude-datasets deezer` to `prepare` or `run`. This selects the other 50 entries by default.
You can still read the saved Deezer results.

On 2026-12-29, [PyG 2.8.1's DeezerEurope loader](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/datasets/deezer_europe.html)
failed to download the file into an empty cache because our environment could not resolve `graphmining.ai`.
This failure occurred before PyG tried to read the file.
[PyG PR #10415](https://github.com/pyg-team/pytorch_geometric/pull/10415/files) proposes taking the first 128 values from each SNAP feature list and padding shorter lists.
Matching the feature count alone does not establish that the inputs match v1.

## Model inputs

All 51 benchmark datasets provide node features.
The default loader converts them to float32, makes edges bidirectional, removes duplicate edges and adds self-loops.

Label preprocessing removes invalid labels and filters rare classes until stratified partitions are feasible.
The remaining classes receive consecutive IDs.
Excluded nodes remain in the graph but belong to no labeled partition.

Every model receives the graph with training and validation labels visible.
Test labels and other unavailable labels are hidden; the shared evaluator retains them for scoring.
See the [shared input interface](custom-models.md#inputs-and-label-access).

Dataset IDs distinguish source and feature versions.
For example, `citeseer`, `citation_citeseer` and `tag_citeseer` are separate benchmark entries.

The catalog records 41 source-corpus families in `graph_family`.
Family members can have different nodes, features and splits.
For example, the Cora variants share a source corpus. `cornell5` is Facebook100 and stays separate from WebKB Cornell.
The default leaderboard gives all 51 entries equal weight.

See the [family-weighting comparison](validation.md#source-family-weighting-sensitivity) for the effect on rankings and the command to reproduce it.

## Dataset catalog

The table lists the released dataset descriptors used in reports.
Feature counts include the fixed text embeddings used by `tag_*` datasets.

<!-- dataset-catalog:start -->
| Dataset ID | Nodes | Features | Classes |
| --- | ---: | ---: | ---: |
| `actor` | 7,600 | 932 | 5 |
| `amazon_computer` | 13,752 | 767 | 10 |
| `amazon_photo` | 7,650 | 745 | 8 |
| `amazon_ratings` | 24,492 | 300 | 5 |
| `amherst41` | 2,235 | 1,193 | 2 |
| `artnet-exp` | 50,405 | 75 | 2 |
| `blogcatalog` | 5,196 | 8,189 | 6 |
| `chameleon` | 890 | 2,325 | 5 |
| `citation_citeseer` | 4,230 | 602 | 6 |
| `citeseer` | 3,327 | 3,703 | 6 |
| `city-reviews` | 148,801 | 204 | 2 |
| `coauthor_cs` | 18,333 | 6,805 | 15 |
| `coauthor_physics` | 34,493 | 8,415 | 5 |
| `cora` | 2,708 | 1,433 | 7 |
| `cora_ml` | 2,995 | 2,879 | 7 |
| `cornell` | 183 | 1,703 | 5 |
| `cornell5` | 18,660 | 4,735 | 2 |
| `dblp` | 17,716 | 1,639 | 4 |
| `deezer` | 28,281 | 128 | 2 |
| `elliptic_bitcoin` | 203,769 | 165 | 2 |
| `facebook_large` | 22,470 | 4,714 | 4 |
| `flickr` | 89,250 | 500 | 7 |
| `full_cora` | 19,793 | 8,710 | 70 |
| `genius` | 421,961 | 12 | 2 |
| `johnshopkins55` | 5,180 | 2,406 | 2 |
| `la` | 240,587 | 37 | 10 |
| `lastfm_asia` | 7,624 | 7,842 | 18 |
| `london` | 568,795 | 37 | 10 |
| `ogbn_arxiv` | 169,343 | 128 | 40 |
| `paris` | 114,127 | 37 | 10 |
| `penn94` | 41,554 | 4,814 | 2 |
| `pubmed` | 19,717 | 500 | 3 |
| `reed98` | 962 | 745 | 2 |
| `shanghai` | 183,917 | 37 | 10 |
| `squirrel` | 2,223 | 2,089 | 5 |
| `tag_bookchild` | 76,875 | 3,072 | 24 |
| `tag_bookhis` | 41,551 | 3,072 | 12 |
| `tag_citeseer` | 3,186 | 3,072 | 6 |
| `tag_cora` | 2,708 | 3,072 | 7 |
| `tag_cornell` | 191 | 3,072 | 5 |
| `tag_pubmed` | 19,717 | 3,072 | 3 |
| `tag_sportsfit` | 173,055 | 3,072 | 13 |
| `tag_texas` | 187 | 3,072 | 4 |
| `tag_washington` | 229 | 3,072 | 5 |
| `tag_wikics` | 11,701 | 3,072 | 10 |
| `tag_wisconsin` | 265 | 3,072 | 5 |
| `texas` | 183 | 1,703 | 4 |
| `tolokers-2` | 11,758 | 19 | 2 |
| `wiki` | 2,405 | 4,973 | 17 |
| `wiki_cs` | 11,701 | 300 | 10 |
| `wisconsin` | 251 | 1,703 | 5 |
<!-- dataset-catalog:end -->

Additional descriptors are in [dataset_statistics.csv](../src/nodeground/reference/dataset_statistics.csv).
Loader mappings are in [the dataset registry](../src/nodeground/data/catalog.py).

Current reports group `actor` under Web (`Web/knowledge`) following the [dataset groups](../src/nodeground/data/groups.py).
The [paper archive](https://huggingface.co/datasets/nums-ai/nodeground/blob/paper-v1/README.md) lists it under `Social/crowdsourcing`.
This affects which datasets contribute to each domain summary. The splits and individual scores are unchanged.
