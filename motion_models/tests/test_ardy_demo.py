"""Check the ARDY launcher without loading model weights."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from motion_models.scripts.ardy_demo import launch, parse_args


class ArdyDemoTest(unittest.TestCase):
    def test_missing_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(SystemExit, "setup_ardy.sh"):
                launch(Path(directory), parse_args([]))

    def test_backend_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout = root / "third_party" / "ardy"
            script = checkout / "scripts" / "run_demo.py"
            script.parent.mkdir(parents=True)
            script.touch()

            for argv in ([], ["--no-compile"], ["--compile"]):
                with self.subTest(argv=argv), patch("os.chdir") as cd, patch("os.execv") as run:
                    launch(root, parse_args(argv))

                    cd.assert_called_once_with(checkout)
                    flags = [] if argv == ["--compile"] else ["--no-compile"]
                    run.assert_called_once_with(sys.executable, [sys.executable, str(script), *flags])
