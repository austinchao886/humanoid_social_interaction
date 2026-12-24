"""Convert agent Markdown to Slack mrkdwn."""
import unittest

from automation.scripts.slack_format import ZERO_WIDTH_SPACE, to_mrkdwn


class HeadingAndBoldTests(unittest.TestCase):
    def test_heading_becomes_a_bold_line(self):
        self.assertEqual(to_mrkdwn("### 1. 程式碼狀態"), "*1. 程式碼狀態*")
        self.assertEqual(to_mrkdwn("## **Plan**"), "*Plan*")

    def test_double_asterisks_become_single(self):
        self.assertEqual(to_mrkdwn("**目前狀態良好。**"), "*目前狀態良好。*")
        self.assertEqual(to_mrkdwn("a __b__ c"), "a *b* c")

    def test_bold_next_to_cjk_gets_zero_width_spaces(self):
        converted = to_mrkdwn("目前**全部**通過")

        self.assertEqual(converted, f"目前{ZERO_WIDTH_SPACE}*全部*{ZERO_WIDTH_SPACE}通過")
        self.assertEqual(to_mrkdwn("Codex：**好**。"),
                         f"Codex：{ZERO_WIDTH_SPACE}*好*{ZERO_WIDTH_SPACE}。")
        self.assertEqual(to_mrkdwn("(**ok**)"), "(*ok*)")

    def test_strikethrough_and_links(self):
        self.assertEqual(to_mrkdwn("~~舊~~ 新"), "~舊~ 新")
        self.assertEqual(to_mrkdwn("見 [PR 49](https://github.com/o/r/pull/49)"),
                         "見 <https://github.com/o/r/pull/49|PR 49>")


class ListAndTableTests(unittest.TestCase):
    def test_dash_bullets_become_bullets(self):
        self.assertEqual(to_mrkdwn("- 一\n  * 二"), "• 一\n  • 二")

    def test_table_rows_become_bullets_without_header(self):
        table = "| 模組 | 目前狀態 |\n|---|---|\n| Data Collection | 已支援 |\n| Teleoperation | 規劃中 |"

        converted = to_mrkdwn("說明\n" + table + "\n結尾")

        self.assertEqual(converted, "說明\n• *Data Collection*：已支援\n• *Teleoperation*：規劃中\n結尾")

    def test_table_with_three_columns(self):
        table = "| 實驗 | 結果 | 備註 |\n|:---|---:|---|\n| PR #47 | 3/3 | 正前方 |"

        self.assertEqual(to_mrkdwn(table), "• *PR #47*：3/3 ｜ 正前方")


class UnchangedTextTests(unittest.TestCase):
    def test_code_and_slack_tokens_are_kept(self):
        text = "`**x**` <@U123> <https://a.b/c|**t**>"

        self.assertEqual(to_mrkdwn(text), text)

    def test_fenced_code_block_is_kept(self):
        text = "```\n### not a heading\n| a | b |\n**x**\n```\n**y**"

        self.assertEqual(to_mrkdwn(text), "```\n### not a heading\n| a | b |\n**x**\n```\n*y*")

    def test_slack_formatted_text_is_unchanged(self):
        text = "*審核通過*: 沒問題\n• `a.py:3` 小建議\n[任務 4] 收到"

        self.assertEqual(to_mrkdwn(text), text)

    def test_single_asterisk_bold_next_to_cjk_gets_zero_width_spaces(self):
        converted = to_mrkdwn("• *Git 狀態*：目前在*main*上")

        self.assertEqual(converted, f"• *Git 狀態*{ZERO_WIDTH_SPACE}：目前在{ZERO_WIDTH_SPACE}*main*{ZERO_WIDTH_SPACE}上")

    def test_conversion_is_idempotent_and_leaves_lone_asterisks(self):
        once = to_mrkdwn("目前**粗體**。")

        self.assertEqual(to_mrkdwn(once), once)
        self.assertEqual(to_mrkdwn("a * b * c"), "a * b * c")


if __name__ == "__main__":
    unittest.main()
