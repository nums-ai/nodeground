"""Build the static leaderboard or preview it on the loopback interface."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

if __package__:
    from .verify_site import verified_files
else:
    from verify_site import verified_files

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "leaderboard"


def build(output):
    _, files, digest = verified_files(ROOT)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Use a new or empty output folder: {output}")
    for source in files:
        if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Unexpected website source: {source}")
        relative = source.relative_to(ROOT)
        if relative == Path("README.md"):
            continue  # Maintainer instructions
        target = output / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target)
    (output / ".nojekyll").touch()
    print(f"Built {output} from snapshot {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New or empty directory for the static build")
    mode.add_argument("--preview", action="store_true", help="Serve a temporary build")
    parser.add_argument("--port", type=int, default=9476)
    args = parser.parse_args()
    if args.output:
        build(args.output)
        return
    with TemporaryDirectory() as root:
        build(Path(root) / PROJECT)
        handler = partial(SimpleHTTPRequestHandler, directory=root)
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as http:
            print(f"http://127.0.0.1:{http.server_port}/{PROJECT}/", flush=True)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
