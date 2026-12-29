# Download, verify and share results

[Documentation](README.md) · [Result package format](result-format.md) · [Read a report](read-reports.md)

You can [compare local runs](read-reports.md#select-inputs-and-scope) with the bundled baseline offline.
Download the full Hugging Face (HF) package to inspect candidate trials or check the released baseline.
Only `cache publish` uploads files.

| Task | Command |
| --- | --- |
| [Download a package](#download-a-package) | `cache fetch` |
| [Check files on disk](#verify-saved-outputs) | `verify` |
| [Compare selected trials with final results](#audit-the-released-baseline) | `audit` |
| [Share a completed experiment](#publish-a-completed-package) | `cache publish` |

## Download a package

The [NodeGround dataset repository](https://huggingface.co/datasets/nums-ai/nodeground) uses `main` for the latest files.
The `v1` tag groups results, fixed splits and graph input notes. The [paper archive](https://huggingface.co/datasets/nums-ai/nodeground/blob/paper-v1/README.md) uses `paper-v1`.

Run these examples from the repository root after [installation](getting-started.md#install).
Online access needs the `hub` extra. For private repositories, sign in with an authorized HF account or set `HF_TOKEN`.

```bash
uv run --extra hub nodeground cache fetch \
  --repo nums-ai/nodeground --revision v1
```

The command verifies a [complete package](result-format.md#identity-and-coverage) and prints its local directory.
The release includes about 1.6 million trials, so validation uses more memory than loading the bundled final scores.

To use the downloaded baseline, pass its directory to `report --baseline-package`.
You can also fetch and report in one step.

```bash
uv run --extra hub nodeground report \
  --baseline-hf nums-ai/nodeground --revision v1 \
  --mode lite --output artifacts/hf-baseline
```

A baseline must cover the requested scope and include the [fixed resource reference pool](analysis-contract.md#resource-overhead).
To compare your own experiment, add `--results artifacts/my-run`.

## Pin and reuse a cache

An online request resolves the branch or tag each time. Use the commit recorded in the HF-backed `report.json` to reproduce that input.
These options apply to `cache fetch` and `report --baseline-hf`.

| Option | Purpose |
| --- | --- |
| `--revision TAG_OR_COMMIT` | Both commands default to `v1`. A full commit SHA pins the exact input. |
| `--path PACKAGE_PATH` | Select the package within the repository. The default is `experiment_results/v1`. |
| `--offline` | Verify and reuse a local copy without network access or the `hub` extra. |
| `--cache-dir DIRECTORY` | Choose a result cache location. |
| `--expected-request request.json` | Require an exact match with the `request` object from the manifest, including scope and search settings. |

Offline mode uses the last locally resolved commit for a branch or tag.
If the package is missing or corrupt, fetch it online to populate or repair the cache.
Packages use the `result-packages/` subdirectory of the [NodeGround cache](datasets.md#cache-location).
If you set `NODEGROUND_CACHE_DIR`, NodeGround uses its `result-packages` subdirectory.
[Graphs and checkpoints](datasets.md#cache-location) use separate directories.

## Verify saved outputs

After the [GCN quickstart](getting-started.md#run-gcn-and-compare), you can verify the package and its report separately.

```bash
uv run nodeground verify --manifest artifacts/quickstart/manifest.json
uv run nodeground verify --manifest artifacts/quickstart/report/report.json
```

| Manifest | What `verify` checks |
| --- | --- |
| `manifest.json` | Package file sizes, hashes, row counts, schema, request fingerprint, scope and selected-trial links |
| `experiment.json`, `report.json`, `audit.json` | Recorded file sizes and hashes plus the `CHECKSUMS.sha256` inventory, including the manifest itself |

Package verification prints `complete` or `partial`. A complete package can include recorded model failures.
Check `status` and `failure_reason` in [the results table](result-format.md#identity-and-coverage) for individual outcomes.
The experiment inventory also covers cells and attempt records.

Verification checks saved files. It does not rerun analysis, recheck external inputs or establish model correctness.
Keep experiment, report and audit outputs in separate directories. A report can live under its run folder.

## Audit the released baseline

Use the exact HF revision pinned by the [bundled manifest](../src/nodeground/reference/manifest.json).
These commands fetch that revision, run the comparison and verify the audit files.

```bash
PACKAGE_DIRECTORY=$(uv run --extra hub python - <<'PY'
from nodeground.cache import fetch_package
from nodeground.integrity import verify_reference

source = verify_reference()["source"]
print(fetch_package(source["repo_id"], revision=source["revision"]).root)
PY
) &&
uv run nodeground audit \
  --hf-results-root "$PACKAGE_DIRECTORY" --output artifacts/baseline-audit &&
uv run nodeground verify --manifest artifacts/baseline-audit/audit.json
```

An outcome of `verified` in `audit.json` means the input hashes matched and the HF final results were identical to the bundled file.
Open `selected-trial-comparison.csv` to compare candidate counts, parameters and metrics for each recorded `selected_trial_id`.
Candidate and final scores can differ even when verification passes. Reports use the final predictions.
The audit does not repeat the search or determine whether the selected candidate was best.

The audit also writes `resource-cells.csv` and `resource-summary.csv` for the final observations.
See [validation and limitations](validation.md) for the checks performed on the release.

## Publish a completed package

Use an existing HF dataset repository with write access. Replace the repository name and choose a distinct path for each experiment.
Reusing a path replaces the three package files in a new commit.

```bash
uv run --extra hub nodeground cache publish \
  --package artifacts/my-run --repo YOUR_ACCOUNT/YOUR_DATASET \
  --path experiments/my-run --message 'Publish my-run results'
```

The command validates the complete package and uploads `manifest.json`, `results.parquet` and `trials.parquet` unchanged.
Reports, logs and resume state stay local. To retrieve the same version later, use `cache fetch` with the same `--repo` and `--path` and pass the returned commit SHA as `--revision`.

`--revision` selects the destination branch and defaults to `main`.
Publication rejects concurrent updates. Use `--parent-commit EXPECTED_SHA` to require a particular parent.
