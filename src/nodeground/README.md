# NodeGround source

For installation and commands, see the [user guides](../../docs/README.md).
For implementation questions, follow the data flow below or jump to [source areas](#source-areas).

## Follow an experiment

```mermaid
flowchart LR
  CLI[cli.py: run] --> Execution[runtime/execution.py]
  Execution --> Worker[runtime/cell_worker.py]
  Worker --> Runner[runtime/runner.py]
  Runner --> Model[models + training + data]
  Model --> Serialize[runtime/serialization.py]
  Serialize --> Package[package.py: results and trials]
  Cache[cache.py: Hugging Face packages] --> Package
  Package --> Results[results.py: effective observations]
  Baseline[reference/results.parquet] --> Results
  Results --> Analysis[analysis + resources + statistics]
  Analysis --> Report[report.py + reporting]
```

Each cell runs one method on one dataset, label ratio and split index in a separate process.
The runtime writes results and candidates through `package.py`, then validates the saved package.
`run --report` reads that package through the same loader as standalone reporting.

Analysis preserves raw observations and prepares effective values once in `results.py` and `resources.py`.
Statistics and renderers consume those values. Reports have their own output manifest.

## Changing the analysis

- Define metric fields in [schema.py](schema.py) and package columns in [package.py](package.py).
- Update analysis rules in [analysis-v1.json](reference/analysis-v1.json) and its manifest checksum. Preserve the frozen protocol and observations.
- Compute ranks and intervals in [statistics.py](statistics.py). Keep replacement logic out of figure renderers.
- Use [integrity.py](integrity.py) for output verification and [audit.py](audit.py) to compare final results with selected trials.

## Source areas

| Area | Responsibility |
| --- | --- |
| [data](data/README.md) | Load graphs, prepare features, apply fixed partitions and define dataset groups. |
| [models](models/README.md) | Define the model interface, registry, settings and implementations. |
| [training](training/README.md) | Share optimization and candidate selection across node-classification models. |
| [runtime](runtime/README.md) | Schedule cells, execute fit/predict, measure resources and serialize results. |
| [integrations](integrations/README.md) | Connect Foundation adapters to external model processes. |
| [reporting](reporting/README.md) | Render figures with shared presentation styles. |
| [reference](reference/README.md) | Supply bundled results, dataset descriptors and analysis policies. |
| [benchmarks](benchmarks/README.md) | Define execution datasets and partitions, with a lock for their sources. |

## Tests

From the repository root, run the CPU suite with small local inputs.

```bash
uv run --extra benchmark pytest -q
```

The tests do not download datasets or checkpoints. Check model changes in the model’s required environment.
