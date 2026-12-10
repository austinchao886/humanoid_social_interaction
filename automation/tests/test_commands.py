"""Classify the owner's Slack messages and build branch names."""
import unittest

from automation.scripts.commands import branch_slug, parse, strip_mention


class CommandTests(unittest.TestCase):
    def test_top_level_message_starts_a_task(self):
        command = parse("Add a left-turn scenario", in_task_thread=False)

        self.assertEqual(command.kind, "new_task")
        self.assertEqual(command.text, "Add a left-turn scenario")

    def test_discussion_prefix_wins_anywhere(self):
        self.assertEqual(parse("討論：下一步做什麼", in_task_thread=False).kind, "discuss")
        self.assertEqual(parse("討論 這樣好嗎", in_task_thread=True).text, "這樣好嗎")

    def test_thread_commands(self):
        self.assertEqual(parse("可以合併", in_task_thread=True).kind, "merge")
        self.assertEqual(parse("停止", in_task_thread=True).kind, "cancel")
        self.assertEqual(parse("繼續", in_task_thread=True).kind, "resume")
        self.assertEqual(parse("也加上右轉", in_task_thread=True).kind, "follow_up")

    def test_merge_words_outside_a_task_start_a_task(self):
        self.assertEqual(parse("可以合併", in_task_thread=False).kind, "new_task")

    def test_empty_message_is_ignored(self):
        self.assertEqual(parse("   ", in_task_thread=True).kind, "ignore")

    def test_strip_mention_removes_only_the_bot(self):
        self.assertEqual(strip_mention("<@B1> hi <@U2>", "B1"), "hi <@U2>")

    def test_branch_slug(self):
        self.assertEqual(branch_slug("Add Left-Turn scenario!"), "add-left-turn-scenario")
        self.assertEqual(branch_slug("加上左轉"), "task")
        self.assertLessEqual(len(branch_slug("word " * 40)), 32)


if __name__ == "__main__":
    unittest.main()
