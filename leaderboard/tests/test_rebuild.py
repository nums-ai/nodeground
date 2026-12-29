"""Keep existing snapshots intact when rebuilding the leaderboard."""

from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import rebuild


class RebuildTests(unittest.TestCase):
    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as folder, patch.object(rebuild.subprocess, "run") as run:
            output = Path(folder)
            current = output / "index.html"
            current.write_text("existing site")
            with self.assertRaises(FileExistsError):
                rebuild.rebuild(output)
            run.assert_not_called()
            self.assertEqual(current.read_text(), "existing site")

    def test_failed_build_leaves_no_partial_output(self):
        with TemporaryDirectory() as folder, patch.object(rebuild.subprocess, "run") as run:
            run.side_effect = CalledProcessError(1, "uv sync")
            with self.assertRaises(CalledProcessError):
                rebuild.rebuild(Path(folder) / "site")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_build_uses_current_source_without_git(self):
        with TemporaryDirectory() as folder, patch.object(rebuild.subprocess, "run") as run:
            output = Path(folder) / "site"
            run.return_value.stdout = "/verified/package\n"
            rebuild.rebuild(output)
            self.assertTrue((output / "index.html").is_file())
            for call in run.call_args_list:
                self.assertEqual(call.args[0][0], "uv")
                self.assertEqual(call.kwargs["cwd"], rebuild.ROOT)
                self.assertNotIn("git", call.args[0])
            self.assertIn("--locked", run.call_args_list[0].args[0])
