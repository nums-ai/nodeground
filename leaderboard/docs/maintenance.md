# Maintain the leaderboard

[Start the local leaderboard](../README.md#preview-locally) to inspect the bundled results.
The [leaderboard workflow](../../.github/workflows/leaderboard.yml) checks changes on pull requests. On `main`, it publishes the verified static files to [GitHub Pages](https://nums-ai.github.io/nodeground/) when the leaderboard or its workflow changes.


## Rebuild the snapshot

From the repository root with Python 3.11 or 3.12 and `uv`, choose a new output directory.

```bash
python3 leaderboard/tools/rebuild.py --output artifacts/leaderboard
```

The command uses the current source tree, installs locked dependencies in a temporary environment, downloads the verified v1 result package and regenerates the site. It checks the exported values and file hashes before writing the output. No models are trained.

Review the data with `git diff --no-index leaderboard/data artifacts/leaderboard/data`. The bundled preview keeps using `leaderboard/data` until you replace those files.

## Verify the bundled site

For the site checks and preview, start in the current NodeGround repository
root in a fresh shell. These commands use Python 3.12 and Node.js.

```bash
cd leaderboard
python3.12 -m venv .venv
source .venv/bin/activate
node --check app.js
python -m compileall -q tools
python -m unittest discover -s tests
python tools/verify_site.py --check-only
```
