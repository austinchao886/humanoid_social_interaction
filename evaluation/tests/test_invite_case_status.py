"""Check resumption against the recorded movie, settings and reference bytes."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

from common.scripts.json_files import write_json
from common.scripts.workspace import WORKSPACE_ROOT
from data_collection.scripts.validation.validate_dataset import sha256_file
from evaluation.scripts.invite_case_status import is_complete


class InviteCaseStatusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        movie = root / "invite_to_exhibit.mp4"
        movie.touch()
        self.reference = root / "reference.npz"
        self.reference.write_bytes(b"original reference")
        self.log = root / "case.log"
        self.log.write_text(f"Running trial\nVideo: {movie}\n")
        self.config = root / "case.yaml"
        self.settings = {"demonstration_reference": str(self.reference), "turn_side": "left"}
        self.config.write_text(yaml.safe_dump(self.settings))
        write_json(root / "trial.json", {
            "settings": self.settings, "demonstration_sha256": sha256_file(self.reference),
        })

    def check_status(self, expected):
        self.assertIs(is_complete(self.config, self.log), expected)
        result = subprocess.run(
            [sys.executable, "-m", "evaluation.scripts.invite_case_status", self.config, self.log],
            cwd=WORKSPACE_ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0 if expected else 1, result.stderr)

    def test_completed_case(self):
        self.check_status(True)

    def test_incomplete_log(self):
        self.log.write_text(self.log.read_text() + "Trial restarted\n")
        self.check_status(False)

    def test_different_settings(self):
        self.config.write_text(yaml.safe_dump({**self.settings, "turn_side": "right"}))
        self.check_status(False)

    def test_changed_reference_digest(self):
        self.reference.write_bytes(b"modified reference")
        self.check_status(False)
