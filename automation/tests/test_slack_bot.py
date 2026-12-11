"""Build the discussion prompt without Slack or Codex."""
import unittest

from automation.scripts.slack_bot import discussion_prompt


class DiscussionPromptTests(unittest.TestCase):
    def test_prompt_keeps_docs_history_and_question_in_order(self):
        prompt = discussion_prompt("RULES", [("使用者", "先做轉身嗎？"), ("Dispatch", "建議先做轉身。")], "那走路呢？")

        self.assertLess(prompt.index("RULES"), prompt.index("先做轉身嗎？"))
        self.assertLess(prompt.index("建議先做轉身。"), prompt.index("那走路呢？"))
        self.assertIn("任務：", prompt)

    def test_prompt_without_history(self):
        self.assertIn("（無）", discussion_prompt("RULES", [], "你好"))


if __name__ == "__main__":
    unittest.main()
