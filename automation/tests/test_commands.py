"""Classify the owner's Slack messages and build branch names."""
import unittest

from automation.scripts.commands import branch_slug, is_owner_message, is_resume, mentions, parse, strip_mention


class CommandTests(unittest.TestCase):
    def test_only_the_task_prefix_starts_a_task(self):
        command = parse("任務：Add a left-turn scenario", in_task_thread=False)

        self.assertEqual(command.kind, "new_task")
        self.assertEqual(command.text, "Add a left-turn scenario")
        self.assertEqual(parse("task: Add x", in_task_thread=False).text, "Add x")

    def test_plain_top_level_message_is_a_discussion(self):
        command = parse("你叫什麼？", in_task_thread=False)

        self.assertEqual(command.kind, "discuss")
        self.assertEqual(command.text, "你叫什麼？")

    def test_bare_task_prefix_is_a_discussion(self):
        self.assertEqual(parse("任務", in_task_thread=False).kind, "discuss")

    def test_discussion_prefix_wins_anywhere(self):
        self.assertEqual(parse("討論：下一步做什麼", in_task_thread=False).kind, "discuss")
        self.assertEqual(parse("討論 這樣好嗎", in_task_thread=True).text, "這樣好嗎")

    def test_thread_commands(self):
        self.assertEqual(parse("可以合併", in_task_thread=True).kind, "merge")
        self.assertEqual(parse("停止", in_task_thread=True).kind, "cancel")
        self.assertEqual(parse("繼續", in_task_thread=True).kind, "resume")
        self.assertEqual(parse("也加上右轉", in_task_thread=True).kind, "follow_up")

    def test_merge_words_outside_a_task_are_a_discussion(self):
        self.assertEqual(parse("可以合併", in_task_thread=False).kind, "discuss")

    def test_messages_to_claude_become_questions_for_claude(self):
        discussion = parse("目前 code base 狀況如何？", in_task_thread=False, to_claude=True)
        reply = parse("這個 PR 有問題嗎？", in_task_thread=True, to_claude=True)

        self.assertEqual(discussion.kind, "ask_claude")
        self.assertEqual(discussion.text, "目前 code base 狀況如何？")
        self.assertEqual(reply.kind, "ask_claude")

    def test_commands_to_claude_keep_their_meaning(self):
        self.assertEqual(parse("任務：加測試", in_task_thread=False, to_claude=True).kind, "new_task")
        self.assertEqual(parse("可以合併", in_task_thread=True, to_claude=True).kind, "merge")
        self.assertEqual(parse("停止", in_task_thread=True, to_claude=True).kind, "cancel")
        self.assertEqual(parse("", in_task_thread=False, to_claude=True).kind, "ignore")

    def test_mentions(self):
        self.assertTrue(mentions("<@U2> 你好", "U2"))
        self.assertFalse(mentions("<@U1> 你好", "U2"))
        self.assertFalse(mentions("<@U1> 你好", None))

    def test_task_prefix_in_a_discussion_thread_starts_a_task(self):
        command = parse("任務：照這樣做", in_task_thread=False, in_thread=True)

        self.assertEqual(command.kind, "new_task")

    def test_reply_in_a_non_task_thread_continues_the_discussion(self):
        command = parse("那右邊呢", in_task_thread=False, in_thread=True)

        self.assertEqual(command.kind, "discuss")
        self.assertEqual(command.text, "那右邊呢")

    def test_only_the_owners_new_messages_in_the_channel_are_accepted(self):
        message = {"type": "message", "user": "U1", "channel": "C1", "text": "hi", "ts": "1.0"}

        self.assertTrue(is_owner_message(message, "U1", "C1"))
        for event in ({**message, "user": "U2"}, {**message, "channel": "C2"},
                      {**message, "bot_id": "B1"}, {**message, "subtype": "message_changed"},
                      {**message, "type": "app_mention"}):
            with self.subTest(event=event):
                self.assertFalse(is_owner_message(event, "U1", "C1"))

    def test_empty_message_is_ignored(self):
        self.assertEqual(parse("   ", in_task_thread=True).kind, "ignore")

    def test_resume_words_match_only_the_whole_message(self):
        self.assertTrue(is_resume(" 繼續 "))
        self.assertFalse(is_resume("繼續做右轉"))

    def test_strip_mention_removes_only_the_bot(self):
        self.assertEqual(strip_mention("<@B1> hi <@U2>", "B1"), "hi <@U2>")

    def test_branch_slug(self):
        self.assertEqual(branch_slug("Add Left-Turn scenario!"), "add-left-turn-scenario")
        self.assertEqual(branch_slug("加上左轉"), "task")
        self.assertLessEqual(len(branch_slug("word " * 40)), 32)


if __name__ == "__main__":
    unittest.main()
