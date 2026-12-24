"""Drive a task through develop, test, PR, review and merge with fake agents and git."""
from pathlib import Path
import re
import tempfile
import types
import unittest

from automation.scripts.dev_agent import AgentReport
from automation.scripts.pipeline import TaskPipeline, Tools
from automation.scripts.reviewer import Review
from automation.scripts.run_requests import RunResult
from automation.scripts.task_store import TaskStore

EVALUATE = re.compile(r"^bash evaluation/run_files/evaluate\.sh --config (?P<config>[A-Za-z0-9_./-]+\.yaml)$")


def report(status="done", run_requests=(), question=""):
    return AgentReport(status, "完成", "Add x", "Add x", "body", tuple(run_requests), question, "session-1")


class FakeGit:
    def __init__(self, worktree):
        self.worktree = worktree
        self.calls = []
        self.dirty = True
        self.changed = ["evaluation/scripts/x.py"]
        self.conflicts = []

    def create_worktree(self, repository, root, branch):
        self.calls.append(("worktree", branch))
        return self.worktree

    def has_changes(self, worktree):
        return self.dirty

    def commit_all(self, worktree, subject):
        self.calls.append(("commit", subject))
        self.dirty = False

    def changed_against_main(self, worktree):
        return self.changed

    def forbidden_files(self, paths):
        return [path for path in paths if path.endswith(".patch")]

    def push(self, worktree, branch):
        self.calls.append(("push", branch))

    def open_pull_request(self, worktree, branch, title, body):
        self.calls.append(("pr", title))
        return 12

    def merge_main(self, worktree):
        return self.conflicts

    def files_with_markers(self, worktree, paths):
        return []

    def merge_pull_request(self, worktree, number):
        self.calls.append(("merge", number))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.worktree = Path(self.folder.name)
        (self.worktree / "trial.yaml").write_text("scenario: front\n")
        self.store = TaskStore(self.worktree / "tasks.sqlite")
        self.settings = types.SimpleNamespace(
            repository=Path("/repo"), worktree_root=Path("/wt"), branch_prefix="codex/agent-",
            max_review_rounds=2, max_run_rounds=2, max_test_fix_rounds=1,
            run_request_patterns=(EVALUATE,), run_timeout_s=5, test_command="tests", test_timeout_s=5)
        self.messages = []
        self.speakers = []
        self.reports = []
        self.reviews = []
        self.prompts = []
        self.commands = []
        self.test_results = []
        self.git = FakeGit(self.worktree)
        tools = Tools(develop=self.fake_develop, review=self.fake_review, run_command=self.fake_run, git=self.git)
        self.shared = []
        self.pipeline = TaskPipeline(self.settings, self.store, self.fake_notify, "U1", tools,
                                     share_files=lambda task, paths, comment: self.shared.append(paths))
        self.task = self.store.create("C1", "1.0", "Add x")

    def tearDown(self):
        self.store.connection.close()
        self.folder.cleanup()

    def fake_notify(self, task, text, speaker="codex"):
        self.messages.append(text)
        self.speakers.append((speaker, text))

    def fake_develop(self, settings, worktree, prompt, session_id=None, register_process=None):
        self.prompts.append(prompt)
        return self.reports.pop(0)

    def fake_review(self, settings, worktree, tests):
        return self.reviews.pop(0)

    def fake_run(self, command, worktree, timeout):
        self.commands.append(command)
        if command.startswith("bash evaluation"):
            (worktree / "trial.mp4").write_bytes(b"video")
        returncode = self.test_results.pop(0) if command == "tests" else 0
        return RunResult(command, returncode, "tail")

    def test_approved_task_opens_a_pr_and_waits_for_merge(self):
        self.reports = [report()]
        self.reviews = [Review("approve", "好", ())]
        self.test_results = [0]

        self.pipeline.start(self.task)

        task = self.store.get(self.task.id)
        self.assertEqual(task.status, "review_passed")
        self.assertEqual(task.pr_number, 12)
        self.assertEqual(task.branch, "codex/agent-1-add-x")
        self.assertIn(("pr", "Add x"), self.git.calls)
        self.assertIn("可以合併", self.messages[-1])
        self.assertTrue(any("開了 PR #12" in text and "🛠 Codex：完成" in text for text in self.messages))
        claude_texts = [text for speaker, text in self.speakers if speaker == "claude"]
        self.assertIn("好", claude_texts[0])
        self.assertIn("可以合併", claude_texts[-1])
        self.assertFalse(any(text.startswith("🔍 Claude：") for text in self.messages))
        self.assertIn("<@U1>", self.messages[-1])

    def test_new_task_gives_codex_the_thread_discussion(self):
        self.reports = [report()]
        self.reviews = [Review("approve", "好", ())]
        self.test_results = [0]

        self.pipeline.start(self.task, [("使用者", "先做左轉")])

        self.assertIn("使用者: 先做左轉", self.prompts[0])
        self.assertLess(self.prompts[0].index("先做左轉"), self.prompts[0].index("Add x"))

    def test_review_changes_loop_stops_at_the_limit(self):
        self.reports = [report(), report(), report()]
        self.reviews = [Review("changes", "改", ({"file": "f", "line": 1, "fix": "fix it"},))] * 3
        self.test_results = [0, 0, 0]

        self.pipeline.start(self.task)

        task = self.store.get(self.task.id)
        self.assertEqual(task.status, "waiting_owner")
        self.assertEqual(task.review_rounds, 2)
        self.assertIn("fix it", self.prompts[1])
        self.assertEqual([call for call in self.git.calls if call[0] == "pr"], [("pr", "Add x")])

    def test_run_requests_are_checked_before_running(self):
        allowed = "bash evaluation/run_files/evaluate.sh --config trial.yaml"
        self.reports = [report("needs_runs", [allowed, "rm -rf /"]), report()]
        self.reviews = [Review("approve", "好", ())]
        self.test_results = [0]

        self.pipeline.start(self.task)

        self.assertEqual(self.commands[0], allowed)
        self.assertNotIn("rm -rf /", self.commands)
        self.assertIn("REFUSED rm -rf /", self.prompts[1])
        self.assertEqual([path.name for path in self.shared[0]], ["trial.mp4"])

    def test_failing_tests_go_back_to_the_developer_then_the_owner(self):
        self.reports = [report(), report()]
        self.test_results = [1, 1]

        self.pipeline.start(self.task)

        self.assertEqual(self.store.get(self.task.id).status, "waiting_owner")
        self.assertIn("container tests failed", self.prompts[1])
        self.assertNotIn("push", [call[0] for call in self.git.calls])

    def test_patch_files_are_never_pushed(self):
        self.git.changed = ["x.patch"]
        self.reports = [report(), report()]

        self.pipeline.start(self.task)

        self.assertIn("forbidden patch", self.prompts[1])
        self.assertNotIn("push", [call[0] for call in self.git.calls])

    def test_blocked_developer_asks_the_owner(self):
        self.reports = [report("blocked", question="要改 Dataset Contract 嗎？")]

        self.pipeline.start(self.task)

        self.assertEqual(self.store.get(self.task.id).status, "waiting_owner")
        self.assertIn("🛠 Codex：要改 Dataset Contract 嗎？", self.messages[-1])

    def test_merge_syncs_tests_and_merges(self):
        task = self.store.update(self.task.id, pr_number=12, branch="codex/agent-1-add-x",
                                 worktree=str(self.worktree), status="review_passed")
        self.test_results = [0]

        self.pipeline.merge(task)

        self.assertEqual(self.store.get(task.id).status, "merged")
        self.assertIn(("merge", 12), self.git.calls)
        self.assertNotIn("remove", [call[0] for call in self.git.calls])
        self.assertFalse(any(speaker == "claude" for speaker, _ in self.speakers))

    def test_merge_without_an_approved_review_warns_then_merges(self):
        task = self.store.update(self.task.id, pr_number=12, branch="codex/agent-1-add-x",
                                 worktree=str(self.worktree), status="waiting_owner")
        self.test_results = [0]

        self.pipeline.merge(task)

        self.assertEqual(self.speakers[0][0], "claude")
        self.assertIn("審核沒有通過", self.speakers[0][1])
        self.assertEqual(self.store.get(task.id).status, "merged")

    def test_merge_without_pr_does_nothing(self):
        self.pipeline.merge(self.task)

        self.assertNotIn("merge", [call[0] for call in self.git.calls])


if __name__ == "__main__":
    unittest.main()
