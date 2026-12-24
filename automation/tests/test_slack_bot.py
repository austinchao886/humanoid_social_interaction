"""Build the discussion prompt and message text without Slack or Codex."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from automation.scripts import git_ops
from automation.scripts.slack_bot import (SlackBot, ask_claude, claude_prompt, discuss, discussion_prompt,
                                          history_speaker, labelled, project_docs, recent_messages,
                                          refresh_task_status)
from automation.scripts.task_store import TaskStore


class DiscussionPromptTests(unittest.TestCase):
    def test_prompt_keeps_docs_history_and_question_in_order(self):
        prompt = discussion_prompt("RULES", [("使用者", "先做轉身嗎？"), ("Dispatch", "建議先做轉身。")], "那走路呢？")

        self.assertLess(prompt.index("RULES"), prompt.index("先做轉身嗎？"))
        self.assertLess(prompt.index("建議先做轉身。"), prompt.index("那走路呢？"))
        self.assertIn("在這個 thread 回覆", prompt)
        self.assertNotIn("新訊息", prompt)

    def test_prompt_without_history(self):
        self.assertIn("（無）", discussion_prompt("RULES", [], "你好"))


class ProjectDocsTests(unittest.TestCase):
    def test_rules_and_memory_come_from_main_and_missing_files_are_skipped(self):
        on_main = {"AGENTS.md": "RULES", "ARCHITECTURE.md": "MODULES", "STATUS.md": "GOAL"}

        with mock.patch("automation.scripts.slack_bot.git_ops") as git_ops:
            git_ops.read_from_main.side_effect = lambda repository, name: on_main.get(name, "")
            with self.assertLogs("humanoid-agents", "WARNING") as logs:
                docs = project_docs(Path("/repo"))

        git_ops.fetch_main.assert_called_once_with(Path("/repo"))
        self.assertIn("--- STATUS.md ---\nGOAL", docs)
        self.assertLess(docs.index("RULES"), docs.index("GOAL"))
        self.assertNotIn("DECISIONS.md", docs)
        self.assertIn("DECISIONS.md", logs.output[0])

    def test_discuss_gives_codex_the_project_memory(self):
        settings = mock.Mock(codex_bin=Path("/bin/codex"), repository=Path("/repo"))
        reply = subprocess.CompletedProcess([], 0, stdout=" 建議先做轉身 ", stderr="")

        with mock.patch("automation.scripts.slack_bot.project_docs", return_value="GOAL"):
            with mock.patch("automation.scripts.slack_bot.subprocess.run", return_value=reply) as run:
                answer = discuss(settings, "下一步？")

        self.assertEqual(answer, "建議先做轉身")
        self.assertIn("GOAL", run.call_args.kwargs["input"])


class ClaudeQuestionTests(unittest.TestCase):
    def test_prompt_is_read_only_and_keeps_history(self):
        prompt = claude_prompt([("使用者", "先看 PR 48")], "有問題嗎？")

        self.assertIn("只能讀", prompt)
        self.assertIn("雙星號", prompt)
        self.assertLess(prompt.index("先看 PR 48"), prompt.index("有問題嗎？"))

    def test_ask_claude_runs_read_only_tools_and_returns_the_result(self):
        settings = mock.Mock(claude_bin=Path("/bin/claude"), repository=Path("/repo"))
        reply = subprocess.CompletedProcess([], 0, stdout=json.dumps({"result": " 狀況良好 "}), stderr="")

        with mock.patch("automation.scripts.slack_bot.subprocess.run", return_value=reply) as run:
            answer = ask_claude(settings, "狀況如何？")

        self.assertEqual(answer, "狀況良好")
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["/bin/claude", "-p"])
        self.assertIn("Read", command)
        self.assertNotIn("Edit", command)
        self.assertEqual(run.call_args.kwargs["cwd"], Path("/repo"))

    def test_ask_claude_reports_a_failed_run(self):
        settings = mock.Mock(claude_bin=Path("/bin/claude"), repository=Path("/repo"))
        reply = subprocess.CompletedProcess([], 1, stdout="", stderr="not logged in")

        with mock.patch("automation.scripts.slack_bot.subprocess.run", return_value=reply):
            with self.assertRaisesRegex(RuntimeError, "not logged in"):
                ask_claude(settings, "狀況如何？")


class SpeakerTests(unittest.TestCase):
    def test_claude_text_is_labelled_only_without_the_claude_app(self):
        self.assertEqual(labelled("通過", "claude", True), "通過")
        self.assertEqual(labelled("通過", "claude", False), "🔍 Claude：通過")
        self.assertEqual(labelled("進度", "codex", False), "進度")

    def test_history_names_each_app(self):
        self.assertEqual(history_speaker({"text": "hi"}), "使用者")
        self.assertEqual(history_speaker({"bot_id": "B1", "bot_profile": {"name": "Claude"}}), "Claude")
        self.assertEqual(history_speaker({"bot_id": "B1"}), "Bot")



class ThreadHistoryTests(unittest.TestCase):
    def test_long_thread_keeps_the_topic_and_the_latest_messages(self):
        messages = [{"ts": str(index), "text": f"m{index}"} for index in range(50)]

        recent = recent_messages(messages, exclude_ts="49", limit=5)

        self.assertEqual([message["text"] for message in recent], ["m0", "m45", "m46", "m47", "m48"])

    def test_short_thread_drops_only_the_message_being_answered(self):
        messages = [{"ts": "1"}, {"ts": "2"}, {"ts": "3"}]

        self.assertEqual(recent_messages(messages, exclude_ts="2"), [{"ts": "1"}, {"ts": "3"}])

    def test_history_reads_every_page(self):
        bot = SlackBot.__new__(SlackBot)
        bot.web = mock.Mock()
        bot.web.conversations_replies.side_effect = [
            {"messages": [{"ts": "1", "text": "主題"}], "response_metadata": {"next_cursor": "next"}},
            {"messages": [{"ts": "2", "text": "回覆"}, {"ts": "3", "text": "現在"}]},
        ]

        history = bot.thread_history("C1", "1", exclude_ts="3")

        self.assertEqual(history, [("使用者", "主題"), ("使用者", "回覆")])
        self.assertEqual(bot.web.conversations_replies.call_args.kwargs["cursor"], "next")


class SafePostTests(unittest.TestCase):
    def test_a_failed_post_is_logged_not_raised(self):
        bot = SlackBot.__new__(SlackBot)
        bot.claude_web = None
        bot.web = mock.Mock()
        bot.web.chat_postMessage.side_effect = RuntimeError("thread_not_found")

        with self.assertLogs("humanoid-agents", "ERROR") as logs:
            bot.post("C1", "1.0", "進度")

        self.assertIn("thread_not_found", logs.output[0])
        self.assertNotIn("reply_broadcast", bot.web.chat_postMessage.call_args.kwargs)


class RefreshStatusTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = TaskStore(Path(self.folder.name) / "tasks.sqlite")

    def tearDown(self):
        self.store.connection.close()
        self.folder.cleanup()

    def task_with_pr(self, status):
        task = self.store.create("C1", "1.0", "Add x")
        return self.store.update(task.id, pr_number=12, status=status)

    def test_pr_merged_outside_slack_closes_the_task(self):
        task = self.task_with_pr("review_passed")

        with mock.patch.object(git_ops, "pull_request_state_on_github", return_value="MERGED"):
            refreshed = refresh_task_status(self.store, Path("/repo"), task)

        self.assertEqual(refreshed.status, "merged")

    def test_open_pr_and_running_task_keep_their_status(self):
        waiting = self.task_with_pr("waiting_owner")
        running = self.task_with_pr("running")

        with mock.patch.object(git_ops, "pull_request_state_on_github", return_value="OPEN") as state:
            self.assertEqual(refresh_task_status(self.store, Path("/repo"), waiting).status, "waiting_owner")
            self.assertEqual(refresh_task_status(self.store, Path("/repo"), running).status, "running")

        state.assert_called_once()

    def test_github_error_keeps_the_stored_status(self):
        task = self.task_with_pr("failed")

        with mock.patch.object(git_ops, "pull_request_state_on_github", side_effect=git_ops.GitError("offline")):
            with self.assertLogs("humanoid-agents", "WARNING"):
                refreshed = refresh_task_status(self.store, Path("/repo"), task)

        self.assertEqual(refreshed.status, "failed")


if __name__ == "__main__":
    unittest.main()
