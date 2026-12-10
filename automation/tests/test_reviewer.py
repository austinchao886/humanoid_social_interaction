"""Read the reviewer's JSON verdict and format it for Slack and the developer."""
import unittest

from automation.scripts import reviewer

REPLY = """Here is the review.
```json
{"verdict": "changes", "summary": "缺測試", "findings": [
  {"file": "a/scripts/x.py", "line": 3, "problem": "沒有測試", "fix": "Add tests for x"}]}
```"""


class ReviewerTests(unittest.TestCase):
    def test_reply_with_prose_and_fence(self):
        review = reviewer.parse_review(reviewer.extract_json(REPLY))

        self.assertEqual(review.verdict, "changes")
        self.assertEqual(review.findings[0]["line"], 3)

    def test_invalid_replies_are_rejected(self):
        with self.assertRaises(ValueError):
            reviewer.extract_json("no json here")
        with self.assertRaises(ValueError):
            reviewer.parse_review({"verdict": "maybe"})

    def test_formatting(self):
        review = reviewer.parse_review(reviewer.extract_json(REPLY))

        slack = reviewer.format_for_slack(review)
        developer = reviewer.format_for_developer(review)

        self.assertIn("需要修改", slack)
        self.assertIn("`a/scripts/x.py:3`", slack)
        self.assertIn("Add tests for x", developer)

    def test_command_limits_tools(self):
        command = reviewer.build_command(type("S", (), {"claude_bin": "/bin/claude"})(), "p")

        self.assertIn("Read", command)
        self.assertNotIn("Edit", command)
        self.assertNotIn("Bash", command)


if __name__ == "__main__":
    unittest.main()
