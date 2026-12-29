# NodeGround licenses and third-party notices

NodeGround's own code is available under [Apache-2.0](LICENSE). The notices below identify the terms for upstream material and separately licensed assets.
Paths beginning with `src/nodeground/` refer to the `nodeground/` package after installation.

## GVT and Node4All

The GVT and Node4All implementations adapted for NodeGround and the two pretrained checkpoints below are available under [Apache-2.0](LICENSE), including for commercial use.

| Implementation | Upstream code license | Checkpoint and upstream grant |
| --- | --- | --- |
| [GVT](src/nodeground/models/foundation/gvt.py) | [Apache-2.0](https://github.com/dooho00/graph-view-space/blob/2c101c6ac69fa4c191191458331e9acb526457ce/LICENSE) | [`mlp/seed_42.pth`](https://github.com/dooho00/graph-view-space/blob/2c101c6ac69fa4c191191458331e9acb526457ce/checkpoints/README.md) |
| [Node4All](src/nodeground/models/foundation/node4all.py) | [Apache-2.0](https://github.com/dooho00/node4all/blob/2692b880b0081af9d03d7b9e2980a33dee85f93f/LICENSE) | [`cgt_enc.pth`](https://github.com/dooho00/node4all/blob/2692b880b0081af9d03d7b9e2980a33dee85f93f/checkpoints/README.md) |

NodeGround downloads the weights separately. The upstream grants cover byte-identical copies from earlier revisions, including the files pinned in [foundation settings](src/nodeground/models/foundation/settings.py). The SHA-256 digests identify the covered files independently of the download revision.

## Other model code and references

The following notices credit upstream work. Each license applies to the material from the corresponding project.
The [model licenses directory](src/nodeground/models/licenses/) contains the license texts and notices shipped with NodeGround.

| Project | Use in NodeGround | Upstream terms |
| --- | --- | --- |
| [GraphAny](https://github.com/DeepGraphLearning/GraphAny/tree/02c810e9977e89bda66f43ad4e206937af37cf26) | PyTorch/PyG adaptation of the inference pipeline | [MIT, © 2024 MilaGraph](src/nodeground/models/licenses/GraphAny-LICENSE) |
| [G2T-FM](https://github.com/yandex-research/G2T-FM/tree/abae6de82d159cdcb6f50a9933402a6a33108543) | Adapted frozen inference in [the external worker](src/nodeground/integrations/g2tfm_external_icl.py) | [Apache-2.0](src/nodeground/models/licenses/G2TFM-LICENSE), [v0.1.0 notice](src/nodeground/models/licenses/G2TFM-v0.1.0-NOTICE) and [component notice](src/nodeground/models/licenses/G2TFM-NOTICE) |
| [GraphPFN](https://github.com/yandex-research/graphpfn/tree/3b9b115490249cc777227c846babfb55f35bd8c4) | Adapter calls an external GraphPFN installation | [Apache-2.0](src/nodeground/models/licenses/GraphPFN-LICENSE) and [notice](src/nodeground/models/licenses/GraphPFN-NOTICE) |
| [NAGphormer](https://github.com/JHL-HUST/NAGphormer/tree/dd709f935d42796adfec74a40443e316626f5433) | Adapted the hop-token encoder and learning rate schedule in [nagphormer.py](src/nodeground/models/supervised/nagphormer.py) | [Apache-2.0](https://github.com/JHL-HUST/NAGphormer/blob/dd709f935d42796adfec74a40443e316626f5433/LICENSE) |
| [NodeFormer](https://github.com/qitianwu/NodeFormer/blob/d77a05fbcc6fdfe6bdb454e9d9804b61cf2e8093/nodeformer.py) | Kernelized attention and relational bias in [nodeformer.py](src/nodeground/models/supervised/nodeformer.py) | [MIT, © 2022 Qitian Wu](src/nodeground/models/licenses/NodeFormer-LICENSE) |
| [NodePFN](https://github.com/jeongwhanchoi/NodePFN/tree/c85933a52c09c02c4e10a88139498d26750fd209/nodepfn) | Adapter runs NodePFN from a separate checkout | [Apache-2.0](https://github.com/jeongwhanchoi/NodePFN/blob/c85933a52c09c02c4e10a88139498d26750fd209/LICENSE) |
| [Polynormer](https://github.com/cornell-zhang/Polynormer/tree/fc8c276c9c5dfbd616d83f65338a3392188a5e08) | Local and global attention in [polynormer.py](src/nodeground/models/supervised/polynormer.py) | [BSD-3-Clause, © 2024 Cornell Zhang Research Group](src/nodeground/models/licenses/Polynormer-LICENSE) |
| [PyTorch Geometric (PyG)](https://github.com/pyg-team/pytorch_geometric/tree/d4e1c45689967a614a7f3d873ad4ba83c4a1f3bd) | SGC propagation in [sgc.py](src/nodeground/models/supervised/sgc.py) and the [dataset download helper](src/nodeground/data/backends/common.py) | [MIT, © 2023 PyG Team](src/nodeground/models/licenses/PyG-LICENSE) |
| [SGFormer](https://github.com/qitianwu/SGFormer/tree/87d36a9b90174569f47531d3f17ea882b84b9626) | Large-graph architecture in [sgformer.py](src/nodeground/models/supervised/sgformer.py) | [MIT, © 2025 Qitian Wu](src/nodeground/models/licenses/SGFormer-LICENSE) |

## Fonts

Reports use five unmodified Roboto v3.016 fonts, © 2011 The Roboto Project Authors.
See the [SIL Open Font License 1.1](src/nodeground/reporting/assets/fonts/Roboto-LICENSE.txt) and [source details](src/nodeground/reporting/assets/fonts/Roboto-SOURCE.txt).

## Results, datasets and weights

See [Reusing results and statistics](src/nodeground/reference/README.md#reusing-results-and-statistics) for the license and attribution instructions for the bundled v1 tables.

The benchmark results and statistics contain information from [ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv), made available under the [ODC Attribution License 1.0 (ODC-BY)](https://opendatacommons.org/licenses/by/1-0/).

We exclude the [historical Deezer Europe NPZ](docs/datasets.md#deezer-europe) pending redistribution permission from the original author.

External dependencies, graph datasets, splits and model weights retain their own terms.
In particular, check the terms for [LimiX-16M](https://huggingface.co/stableai-org/LimiX-16M) and [TabPFNv2](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) separately from the adapters.
See [dataset sources](docs/datasets.md#sources-and-verification) and [model downloads](docs/foundation-models.md#downloads-access-and-licenses).

## Model papers

Use these references when citing methods evaluated in NodeGround. The license notices above cover code and other materials separately.

### Supervised methods

| Method | Paper | Reference |
| --- | --- | --- |
| APPNP | [Predict then Propagate: Graph Neural Networks meet Personalized PageRank](https://arxiv.org/abs/1810.05997) | Gasteiger et al., ICLR 2019 |
| FAGCN | [Beyond Low-frequency Information in Graph Convolutional Networks](https://arxiv.org/abs/2101.00797) | Bo et al., AAAI 2021 |
| GAT | [Graph Attention Networks](https://arxiv.org/abs/1710.10903) | Veličković et al., ICLR 2018 |
| GATv2 | [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491) | Brody et al., ICLR 2022 |
| GCN | [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) | Kipf and Welling, ICLR 2017 |
| GCNII | [Simple and Deep Graph Convolutional Networks](https://arxiv.org/abs/2007.02133) | Chen et al., ICML 2020 |
| GPRGNN | [Adaptive Universal Generalized PageRank Graph Neural Network](https://arxiv.org/abs/2006.07988) | Chien et al., ICLR 2021 |
| GraphSAGE | [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) | Hamilton et al., NeurIPS 2017 |
| LINKX | [Large Scale Learning on Non-Homophilous Graphs: New Benchmarks and Strong Simple Methods](https://arxiv.org/abs/2110.14446) | Lim et al., NeurIPS 2021 |
| NAGphormer | [NAGphormer: A Tokenized Graph Transformer for Node Classification in Large Graphs](https://arxiv.org/abs/2206.04910) | Chen et al., ICLR 2023 |
| NodeFormer | [NodeFormer: A Scalable Graph Structure Learning Transformer for Node Classification](https://arxiv.org/abs/2306.08385) | Wu et al., NeurIPS 2022 |
| Polynormer | [Polynormer: Polynomial-Expressive Graph Transformer in Linear Time](https://arxiv.org/abs/2403.01232) | Deng et al., ICLR 2024 |
| SGC | [Simplifying Graph Convolutional Networks](https://arxiv.org/abs/1902.07153) | Wu et al., ICML 2019 |
| SGFormer | [SGFormer: Simplifying and Empowering Transformers for Large-Graph Representations](https://arxiv.org/abs/2306.10759) | Wu et al., NeurIPS 2023 |

### Foundation methods

| Method | Paper | Reference |
| --- | --- | --- |
| G2T-FM | [Turning Tabular Foundation Models into Graph Foundation Models](https://arxiv.org/abs/2508.20906) | Eremeev et al., arXiv 2025 |
| GraphAny | [Fully-inductive Node Classification on Arbitrary Graphs](https://arxiv.org/abs/2405.20445) | Zhao et al., ICLR 2025 |
| GraphPFN | [GraphPFN: A Prior-Data Fitted Graph Foundation Model](https://arxiv.org/abs/2509.21489) | Eremeev et al., ICML 2026 |
| GVT | [View Space: Learning Representation across Arbitrary Graphs](https://arxiv.org/abs/2512.11561) | Lee et al., ICML 2026 |
| Node4All | [Node4All: Learning Node Representation Beyond Datasets](https://arxiv.org/abs/2607.17272) | Lee and Yoo, KDD 2026 |
| NodePFN | [Learning Posterior Predictive Distributions for Node Classification from Synthetic Graph Priors](https://arxiv.org/abs/2604.19028) | Choi et al., ICLR 2026 |
