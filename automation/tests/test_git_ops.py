"""Exercise worktree, commit and merge helpers against a local bare origin."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from automation.scripts import git_ops


def run(args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


class GitOpsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.origin = root / "origin.git"
        self.repository = root / "repo"
        run(["git", "init", "-q", "--bare", "-b", "main", str(self.origin)], root)
        run(["git", "clone", "-q", str(self.origin), str(self.repository)], root)
        for key, value in (("user.name", "Test"), ("user.email", "test@example.com")):
            run(["git", "config", key, value], self.repository)
        (self.repository / "notes.txt").write_text("one\n")
        run(["git", "add", "."], self.repository)
        run(["git", "commit", "-q", "-m", "Start"], self.repository)
        run(["git", "push", "-q", "origin", "HEAD:main"], self.repository)
        self.worktree = git_ops.create_worktree(self.repository, root / "tasks", "codex/agent-1-x")

    def tearDown(self):
        self.folder.cleanup()

    def test_commit_and_changed_files(self):
        (self.worktree / "new.py").write_text("x = 1\n")

        self.assertTrue(git_ops.has_changes(self.worktree))
        git_ops.commit_all(self.worktree, "Add new")

        self.assertFalse(git_ops.has_changes(self.worktree))
        self.assertEqual(git_ops.changed_against_main(self.worktree), ["new.py"])
        self.assertEqual(git_ops.forbidden_files(["a.patch", "b.py", "c.diff"]), ["a.patch", "c.diff"])

    def test_read_from_main_ignores_local_edits_and_missing_files(self):
        (self.repository / "notes.txt").write_text("local draft\n")

        git_ops.fetch_main(self.repository)

        self.assertEqual(git_ops.read_from_main(self.repository, "notes.txt"), "one")
        self.assertEqual(git_ops.read_from_main(self.repository, "missing.md"), "")

    def test_fetch_main_keeps_the_last_revision_when_origin_is_unreachable(self):
        run(["git", "remote", "set-url", "origin", str(self.origin) + "-gone"], self.repository)

        git_ops.fetch_main(self.repository)

        self.assertEqual(git_ops.read_from_main(self.repository, "notes.txt"), "one")

    def test_merge_main_reports_conflicts_and_markers(self):
        (self.worktree / "notes.txt").write_text("task\n")
        git_ops.commit_all(self.worktree, "Task edit")
        (self.repository / "notes.txt").write_text("main\n")
        run(["git", "commit", "-q", "-am", "Main edit"], self.repository)
        run(["git", "push", "-q", "origin", "HEAD:main"], self.repository)

        conflicted = git_ops.merge_main(self.worktree)

        self.assertEqual(conflicted, ["notes.txt"])
        self.assertEqual(git_ops.files_with_markers(self.worktree, conflicted), ["notes.txt"])

    def test_clean_merge_returns_no_conflicts(self):
        (self.repository / "other.txt").write_text("main\n")
        run(["git", "add", "."], self.repository)
        run(["git", "commit", "-q", "-m", "Main add"], self.repository)
        run(["git", "push", "-q", "origin", "HEAD:main"], self.repository)

        self.assertEqual(git_ops.merge_main(self.worktree), [])
        self.assertTrue((self.worktree / "other.txt").is_file())


if __name__ == "__main__":
    unittest.main()
