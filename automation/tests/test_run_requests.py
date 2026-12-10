"""Allow only listed simulation commands and capture their results."""
from pathlib import Path
import re
import tempfile
import unittest

from automation.scripts import run_requests

PATTERNS = (re.compile(r"^bash evaluation/run_files/evaluate\.sh --config (?P<config>[A-Za-z0-9_./-]+\.yaml)$"),)


class RunRequestTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.worktree = Path(self.folder.name)
        (self.worktree / "trial.yaml").write_text("scenario: front\n")
        (self.worktree / "manual.yaml").write_text("mode: manual\n")

    def tearDown(self):
        self.folder.cleanup()

    def test_allowed_command_passes(self):
        request = "bash evaluation/run_files/evaluate.sh --config trial.yaml"

        self.assertEqual(run_requests.validate(request, PATTERNS, self.worktree), request)

    def test_other_commands_are_refused(self):
        for request in ("docker run sonic_tracker", "bash evaluation/run_files/evaluate.sh --config trial.yaml; rm -rf ~",
                        "bash evaluation/run_files/evaluate.sh --config missing.yaml",
                        "bash evaluation/run_files/evaluate.sh --config ../outside.yaml",
                        "bash evaluation/run_files/evaluate.sh --config manual.yaml"):
            with self.subTest(request=request), self.assertRaises(ValueError):
                run_requests.validate(request, PATTERNS, self.worktree)

    def test_run_keeps_exit_code_and_tail(self):
        result = run_requests.run("for i in 1 2 3; do echo line$i; done; exit 3", self.worktree, 10, tail_lines=2)

        self.assertEqual(result.returncode, 3)
        self.assertEqual(result.output_tail, "line2\nline3")

    def test_run_reports_a_timeout(self):
        result = run_requests.run("sleep 5", self.worktree, 0.2)

        self.assertEqual(result.returncode, 124)
        self.assertIn("Timed out", result.output_tail)


if __name__ == "__main__":
    unittest.main()
