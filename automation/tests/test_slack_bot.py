"""Build the discussion prompt and message text without Slack or Codex."""
import unittest

from automation.scripts.slack_bot import discussion_prompt, history_speaker, labelled


class DiscussionPromptTests(unittest.TestCase):
    def test_prompt_keeps_docs_history_and_question_in_order(self):
        prompt = discussion_prompt("RULES", [("使用者", "先做轉身嗎？"), ("Dispatch", "建議先做轉身。")], "那走路呢？")

        self.assertLess(prompt.index("RULES"), prompt.index("先做轉身嗎？"))
        self.assertLess(prompt.index("建議先做轉身。"), prompt.index("那走路呢？"))
        self.assertIn("任務：", prompt)

    def test_prompt_without_history(self):
        self.assertIn("（無）", discussion_prompt("RULES", [], "你好"))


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
