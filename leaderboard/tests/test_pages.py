"""Check that Pages serves just the reviewed runtime files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import pages


class PagesTests(unittest.TestCase):
    def test_pages_inventory(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "site"
            pages.build(output)
            paths = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
            _, files, _ = pages.verified_files(pages.ROOT)
            expected = {p.relative_to(pages.ROOT).as_posix() for p in files}
            self.assertEqual(paths, (expected - {"README.md"}) | {".nojekyll"})
            for name in paths - {".nojekyll"}:
                self.assertEqual((output / name).read_bytes(), (pages.ROOT / name).read_bytes())

    def test_reject_nonempty_output(self):
        with TemporaryDirectory() as tmp:
            unrelated = Path(tmp) / ".env"
            unrelated.write_text("unrelated")
            with self.assertRaisesRegex(SystemExit, "new or empty"):
                pages.build(Path(tmp))
            self.assertEqual(unrelated.read_text(), "unrelated")
