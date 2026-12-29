<div align="center">
  <img src="docs/assets/nodeground.svg" alt="NodeGround — Node Classification Benchmark" width="300">
</div>

NodeGround compares **21 node classification methods** across [51 dataset entries](docs/datasets.md#dataset-catalog).
The 36 configurations cover 15 supervised methods with default and tuned settings, plus six foundation models.

<a name="local-leaderboard"></a>
[Paper](https://arxiv.org/abs/2609.39673) · [Leaderboard](https://nums-ai.github.io/nodeground/) · [Dataset](https://huggingface.co/datasets/nums-ai/nodeground) · [Quickstart](docs/getting-started.md) · [Documentation](docs/README.md)

## Export results

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to generate CSV tables and PDF figures without training.

```bash
uv sync --locked --python 3.12
uv run nodeground report --mode lite --output artifacts/baseline
```

Open `artifacts/baseline/leaderboard.csv`. Lite uses split 0. To match the leaderboard defaults, use `--mode full` and select `50-25-25` in the CSV.
See [how to read a report](docs/read-reports.md) and [validation limits](docs/validation.md).

## Run a model

Start with the [GCN quickstart](docs/getting-started.md) on CPU.
For a full run, [supply the Deezer NPZ](docs/datasets.md#deezer-europe). Use `--exclude-datasets deezer` to run the other 50 entries.

- [Run built-in models](docs/run-models.md) or [set up pretrained models](docs/foundation-models.md)
- [Evaluate your own model](docs/custom-models.md)
- [Verify and share results](docs/manage-results.md)

## Citation

```bibtex
@misc{lee2026nodegroundnodeclassificationbenchmark,
  title={NodeGround: A Node Classification Benchmark in the Graph Foundation Model Era},
  author={Jinmo Lee and Dooho Lee and Minho Jeong and Jaemin Yoo},
  year={2026},
  eprint={2609.39673},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2609.39673},
}
```

## Contributors

[Jinmo Lee](https://github.com/morcellinus) · [Dooho Lee](https://github.com/dooho00) · [Minho Jeong](https://github.com/Chessjeong)

## License

NodeGround is licensed under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for model, dataset and checkpoint terms, and [reuse guidance](src/nodeground/reference/README.md#reusing-results-and-statistics) for results and statistics.
