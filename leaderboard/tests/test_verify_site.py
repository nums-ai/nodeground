"""Check the website inventory."""


from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import verify_site


ROOT = Path(__file__).resolve().parents[1]


class SiteVerificationTests(unittest.TestCase):
    def test_check_only_verifies_runtime_files(self):
        output = StringIO()
        with patch("sys.argv", ["verify_site", "--folder", str(ROOT), "--check-only"]), \
             redirect_stdout(output):
            verify_site.main()

        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["website_files"], 27)

    def test_unknown_option_is_rejected(self):
        with patch("sys.argv", ["verify_site", "--unknown"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                verify_site.main()
        self.assertEqual(error.exception.code, 2)
