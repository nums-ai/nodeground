# Foundation model setup

[Documentation](README.md) · [Run models](run-models.md)

Choose a model below and install its environment first.
Then prepare its assets, check the setup and run it.
All models need the `benchmark` extra and a writable [download cache](datasets.md#cache-location).
NodeGround launches GraphPFN, G2T-FM and NodePFN in separate Python environments.

| Method ID | Environment |
| --- | --- |
| `graphany_arxiv` | Benchmark + `graphany` extra |
| `gvt`, `node4all` | Benchmark |
| `nodepfn` | Separate NodePFN environment |
| `graphpfn` | Separate GraphPFN 1.3 environment |
| `g2tfm` | Separate G2T-FM environment |

## Inspect settings and check setup

Inspect a model's defaults and search space before running it:

```bash
uv run nodeground methods --method METHOD
```

Each setup below follows `prepare → check → run`.
`prepare` downloads the assets. `check` checks local settings, paths, Python, checkpoint hashes and imports without running the model.
Use the run's `--config` for both commands. Skipped import checks appear as `not_checked`.
`run` can also prepare missing assets before timing.

For GraphPFN and G2T-FM, keep the external `DEVICE` setting at `auto` to follow `--device`.
An explicit setting must match the run's logical device.
For candidate budgets, use the [benchmark script](../scripts/README.md).
For work measured in each phase, see [timing fields](timing-fields.md#built-in-foundation-models).

## GraphAny, GVT and Node4All

GraphAny needs the `graphany` extra to read its checkpoint configuration:

```bash
uv sync --locked --extra benchmark --extra graphany
uv run --extra benchmark --extra graphany nodeground prepare --datasets cora --methods graphany_arxiv
uv run --extra benchmark --extra graphany nodeground run --methods graphany_arxiv \
  --experiment graphany-cora --datasets cora --ratios 50-25-25 \
  --device cpu --output artifacts/graphany-cora
```

GVT and Node4All need only the benchmark extra.
Preparation downloads and verifies their pinned encoder checkpoints.
They keep the encoder frozen and train a downstream predictor using training labels.
Validation loss selects the predictor checkpoint.
Configure predictor training with the `predictor_*` settings.

Node4All encodes the graph before training the predictor.
On large graphs this can dominate runtime, even with few predictor epochs.
`node4all_feature_budget` controls encoding chunk size and memory use while retaining all evaluated nodes.

## GraphPFN 1.3

GraphPFN 1.3 uses the official source and its own dependency environment.
Clone the pinned revision and install its locked dependencies:

```bash
git clone https://github.com/yandex-research/graphpfn /path/to/graphpfn
cd /path/to/graphpfn
git checkout 3b9b115490249cc777227c846babfb55f35bd8c4
uv sync --locked --python 3.12
```

This revision uses Torch 2.4 and Deep Graph Library (DGL) CUDA 11.8 wheels.
Use a compatible Linux/CUDA environment; see the pinned [installation configuration](https://github.com/yandex-research/graphpfn/blob/3b9b115490249cc777227c846babfb55f35bd8c4/pyproject.toml).

Return to the NodeGround checkout and create the integration file:

```bash
mkdir -p ~/.config/nodeground/integrations
cp examples/integrations/graphpfn.env.example ~/.config/nodeground/integrations/graphpfn.env
```

Set `GRAPHPFN_PYTHON` to the environment's Python executable and `GRAPHPFN_SOURCE_DIR` to the source checkout.
Use absolute paths, then prepare, check and run:

```bash
uv run --extra benchmark nodeground prepare --datasets cora --methods graphpfn --device cuda:0
uv run --extra benchmark nodeground check --method graphpfn
uv run --extra benchmark nodeground run --methods graphpfn \
  --experiment graphpfn-cora --datasets cora --ratios 50-25-25 \
  --device cuda:0 --search-budget 2 --output artifacts/graphpfn-cora
```

GraphPFN needs both its adapter checkpoint and the LimiX-16M base weights.
Downloaded weights use pinned revisions and are verified by SHA-256.
For offline use, set `GRAPHPFN_CHECKPOINT_PATH` to the adapter checkpoint.
Populate the pinned Hugging Face (HF) cache for LimiX-16M or place the matching `LimiX-16M.ckpt` in the external source's `checkpoints/` directory.
Use `GRAPHPFN_ENV_FILE` to select a different integration file.

## G2T-FM

G2T-FM requires a separate environment with Python 3.12.9.
Clone the pinned revision and install its locked dependencies:

```bash
git clone https://github.com/yandex-research/G2T-FM /path/to/g2tfm
cd /path/to/g2tfm
git checkout abae6de82d159cdcb6f50a9933402a6a33108543
uv sync --locked --python 3.12.9
```

Return to the NodeGround checkout and create the integration file:

```bash
mkdir -p ~/.config/nodeground/integrations
cp examples/integrations/g2tfm.env.example ~/.config/nodeground/integrations/g2tfm.env
```

Set `G2TFM_PYTHON` to the environment's Python executable and `G2TFM_SOURCE_DIR` to the source checkout.
Use absolute paths, then prepare the assets, check the setup and run:

```bash
uv run --extra benchmark nodeground prepare --datasets cora --methods g2tfm --device cuda:0
uv run --extra benchmark nodeground check --method g2tfm
uv run --extra benchmark nodeground run --methods g2tfm \
  --experiment g2tfm-cora --datasets cora --ratios 50-25-25 \
  --device cuda:0 --output artifacts/g2tfm-cora
```

Preparation downloads and verifies the pinned TabPFNv2 classifier checkpoint.
For offline use, set `G2TFM_CLASSIFIER_CHECKPOINT_PATH` to that checkpoint.
Use `G2TFM_ENV_FILE` to select a different integration file.

G2T-FM uses the frozen classifier without gradient training (`n_epochs=0`).
For datasets with more than ten classes, it uses **error-correcting output codes (ECOC)** to combine multiple classifier outputs.
Automatic mixed precision (AMP) is enabled by default on CUDA devices that support bfloat16 (`g2tfm_amp=true`).
Set `methods.g2tfm.g2tfm_amp` to `false` for full precision.
Results record the selected setting.

## NodePFN

NodePFN runs from a separate source checkout in a Python 3.11 environment.
For Linux/CUDA 12.1 inference, install:

```bash
git clone --branch v1.0.0 https://github.com/jeongwhanchoi/NodePFN /path/to/nodepfn
uv venv --python 3.11 /path/to/nodepfn/.venv
uv pip install --python /path/to/nodepfn/.venv/bin/python \
  "torch==2.2.0" --index-url https://download.pytorch.org/whl/cu121
uv pip install --python /path/to/nodepfn/.venv/bin/python \
  numpy==1.26.4 scipy==1.17.1 scikit-learn==1.4.0 pandas==2.2.3 \
  torch-geometric==2.3.1 ConfigSpace==0.4.21 \
  gdown==5.2.0 huggingface-hub==0.33.1 ogb==1.3.6 \
  "fastprogress>=1,<2" tqdm pyyaml requests matplotlib pyarrow psutil networkx
```

ConfigSpace requires a C/C++ compiler.
Install build tools or set `CC`/`CXX` before the second install command.
See the pinned [requirements](https://github.com/jeongwhanchoi/NodePFN/blob/v1.0.0/requirements.txt) for the upstream dependency stack.

Return to the NodeGround checkout and create `nodepfn.json` with the source and Python paths:

```json
{
  "methods": {
    "nodepfn": {
      "nodepfn_source_path": "/path/to/nodepfn",
      "nodepfn_subprocess_python": "/path/to/nodepfn/.venv/bin/python"
    }
  }
}
```

```bash
uv run --extra benchmark nodeground prepare --datasets cora --methods nodepfn --config nodepfn.json --device cuda:0
uv run --extra benchmark nodeground check --method nodepfn --config nodepfn.json
uv run --extra benchmark nodeground run --methods nodepfn \
  --experiment nodepfn-cora --datasets cora --ratios 50-25-25 \
  --config nodepfn.json --search-budget 2 --device cuda:0 \
  --output artifacts/nodepfn-cora
```

Preparation downloads and verifies the epoch-30 checkpoint.
Set `nodepfn_checkpoint_path` for an offline checkpoint.
Custom weights also require their matching `nodepfn_checkpoint_sha256`.
`nodepfn_subprocess_timeout_sec` limits each candidate subprocess.
Datasets with more than 20 classes use ECOC.

## Downloads, access and licenses

Downloaded weights and external source trees stay in local caches.
Their pinned revisions and hashes are in [Foundation settings](../src/nodeground/models/foundation/settings.py) and [external integrations](../src/nodeground/integrations).
The GVT and Node4All implementations and their pretrained checkpoints are licensed under Apache-2.0, including for commercial use.
The [third-party notices](../THIRD_PARTY_NOTICES.md) distinguish these implementations from upstream code and separately downloaded assets.
Check each provider's terms before using or redistributing source trees, weights or datasets.

- [GraphAny license](https://github.com/DeepGraphLearning/GraphAny/blob/02c810e9977e89bda66f43ad4e206937af37cf26/LICENSE)
- [GVT license](https://github.com/dooho00/graph-view-space/blob/2c101c6ac69fa4c191191458331e9acb526457ce/LICENSE)
- [Node4All license](https://github.com/dooho00/node4all/blob/2692b880b0081af9d03d7b9e2980a33dee85f93f/LICENSE)
- [GraphPFN source and notices](https://github.com/yandex-research/graphpfn/tree/3b9b115490249cc777227c846babfb55f35bd8c4), [adapter weights](https://huggingface.co/eremeev-d/graphpfn-1.3) and [LimiX-16M base weights](https://huggingface.co/stableai-org/LimiX-16M)
- [G2T-FM component notices](https://github.com/yandex-research/G2T-FM/blob/abae6de82d159cdcb6f50a9933402a6a33108543/NOTICE) and [TabPFNv2 weights](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)
- NodePFN — [Apache-2.0](https://github.com/jeongwhanchoi/NodePFN/blob/c85933a52c09c02c4e10a88139498d26750fd209/LICENSE)

For HF authentication and fixed partitions, see [Datasets and access](datasets.md).
