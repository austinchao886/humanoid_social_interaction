"""Build Codex commands and read its structured report."""
from pathlib import Path
import types
import unittest

from automation.scripts import dev_agent

SETTINGS = types.SimpleNamespace(codex_bin=Path("/bin/codex"), codex_sandbox="workspace-write")
REPORT = {"status": "done", "summary": "s", "commit_subject": "Add x", "pr_title": "", "pr_body": "b",
          "run_requests": [], "question": ""}


class DevAgentTests(unittest.TestCase):
    def test_new_and_resumed_commands(self):
        new = dev_agent.build_command(SETTINGS, Path("/w"), Path("/s.json"), Path("/r.json"))
        resumed = dev_agent.build_command(SETTINGS, Path("/w"), Path("/s.json"), Path("/r.json"), "abc")

        self.assertEqual(new[:2], ["/bin/codex", "exec"])
        self.assertIn('sandbox_mode="workspace-write"', new)
        self.assertEqual(new[new.index("-C") + 1], "/w")
        self.assertEqual(resumed[:3], ["/bin/codex", "exec", "resume"])
        self.assertEqual(resumed[-2:], ["abc", "-"])

    def test_session_comes_from_the_event_stream(self):
        stdout = 'not json\n{"type":"thread.started","thread_id":"t-1"}\n{"type":"turn.completed"}\n'

        self.assertEqual(dev_agent.session_from_events(stdout), "t-1")
        self.assertIsNone(dev_agent.session_from_events("{}"))

    def test_report_fills_a_missing_title(self):
        report = dev_agent.parse_report(REPORT, "t-1")

        self.assertEqual(report.pr_title, "Add x")
        self.assertEqual(report.session_id, "t-1")

    def test_report_rejects_missing_fields_or_unknown_status(self):
        with self.assertRaises(ValueError):
            dev_agent.parse_report({"status": "done"}, None)
        with self.assertRaises(ValueError):
            dev_agent.parse_report({**REPORT, "status": "maybe"}, None)

    def test_prompt_carries_the_hardware_limit(self):
        self.assertIn("Never start sonic_tracker", dev_agent.first_prompt("task"))

    def test_prompt_puts_the_thread_discussion_before_the_task(self):
        prompt = dev_agent.first_prompt("Add x", [("使用者", "先做左轉"), ("Codex", "建議先加測試")])

        self.assertIn("STATUS.md", prompt)
        self.assertLess(prompt.index("使用者: 先做左轉"), prompt.index("Codex: 建議先加測試"))
        self.assertLess(prompt.index("建議先加測試"), prompt.index("Add x"))

    def test_prompt_without_discussion(self):
        self.assertIn("(none)", dev_agent.first_prompt("Add x"))


if __name__ == "__main__":
    unittest.main()
