"""Build the discussion prompt and message text without Slack or Codex."""
import json
from pathlib import Path
import subprocess
import unittest
from unittest import mock

from automation.scripts.slack_bot import (ask_claude, claude_prompt, discuss, discussion_prompt, history_speaker,
                                          labelled, project_docs)


class DiscussionPromptTests(unittest.TestCase):
    def test_prompt_keeps_docs_history_and_question_in_order(self):
        prompt = discussion_prompt("RULES", [("使用者", "先做轉身嗎？"), ("Dispatch", "建議先做轉身。")], "那走路呢？")

        self.assertLess(prompt.index("RULES"), prompt.index("先做轉身嗎？"))
        self.assertLess(prompt.index("建議先做轉身。"), prompt.index("那走路呢？"))
        self.assertIn("任務：", prompt)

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
        self.assertIn("Slack mrkdwn", prompt)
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


if __name__ == "__main__":
    unittest.main()
