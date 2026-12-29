"""Rebuild the v1 leaderboard from the current source tree without changing the preview."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

TOOLS = Path(__file__).resolve().parent
SITE = TOOLS.parent
ROOT = SITE.parent


def rebuild(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = json.loads((ROOT / "src/nodeground/reference/manifest.json").read_text())["source"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", UV_NO_PROGRESS="1")
    for key in ("VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT", "UV_PYTHON"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "site"
        env["UV_PROJECT_ENVIRONMENT"] = str(Path(tmp) / ".venv")

        def run(*args, **kwargs):
            return subprocess.run(args, cwd=ROOT, check=True, env=env, **kwargs)

        run("uv", "sync", "--locked", "--extra", "hub", "--python", "3.12")
        uv = ("uv", "run", "--no-sync")
        package = run(*uv, "nodeground", "cache", "fetch", "--repo", source["repo_id"],
                      "--revision", source["revision"], stdout=subprocess.PIPE, text=True).stdout.strip()
        stage.mkdir()
        for name in ("README.md", "LICENSE", "index.html", "styles.css", "app.js"):
            shutil.copyfile(SITE / name, stage / name)
        shutil.copytree(SITE / "assets", stage / "assets")
        data = stage / "data"
        run(*uv, "python", TOOLS / "export_data.py", "--source-package", package,
            "--output", data / "leaderboard.json")
        run(*uv, "python", TOOLS / "export_comparisons.py", "--source-package", package,
            "--data-directory", data, "--output", data / "comparisons.json")
        run(*uv, "python", TOOLS / "validate_snapshot.py", "--root", stage)
        run(*uv, "python", TOOLS / "verify_site.py", "--folder", stage, "--check-only")
        stage.rename(output)
    print(f"Verified site: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    rebuild(parser.parse_args().output)
