"""Check Slack secret formats and the file permissions they are saved with."""
from pathlib import Path
import stat
import tempfile
import unittest

from automation.scripts.save_secrets import merged_with_saved, save, validate
from common.scripts.json_files import read_json

GOOD = {"bot_token": " xoxb-1-2-abc ", "app_token": "xapp-1-A1-xyz", "owner_id": "U012ABCDEF",
        "channel_id": "C0123ABCDE"}


class SaveSecretsTests(unittest.TestCase):
    def test_valid_values_are_trimmed(self):
        self.assertEqual(validate(GOOD)["bot_token"], "xoxb-1-2-abc")

    def test_invalid_or_missing_values_are_named(self):
        bad = {**GOOD, "bot_token": "xapp-wrong", "channel_id": ""}

        with self.assertRaises(ValueError) as caught:
            validate(bad)

        self.assertIn("bot_token", str(caught.exception))
        self.assertIn("channel_id", str(caught.exception))
        self.assertNotIn("owner_id", str(caught.exception))

    def test_claude_token_is_optional_but_checked(self):
        self.assertNotIn("claude_bot_token", validate({**GOOD, "claude_bot_token": " "}))
        self.assertEqual(validate({**GOOD, "claude_bot_token": "xoxb-9-c"})["claude_bot_token"], "xoxb-9-c")
        with self.assertRaises(ValueError) as caught:
            validate({**GOOD, "claude_bot_token": "xapp-wrong"})
        self.assertIn("claude_bot_token", str(caught.exception))

    def test_only_entered_values_replace_saved_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "slack.json"
            save(path, GOOD)

            merged = merged_with_saved(path, {"claude_bot_token": "xoxb-9-c"})

            self.assertEqual(merged["claude_bot_token"], "xoxb-9-c")
            self.assertEqual(merged["owner_id"], "U012ABCDEF")
            self.assertEqual(merged_with_saved(Path(folder) / "missing.json", {"a": "b"}), {"a": "b"})

    def test_saved_file_is_private(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "slack.json"

            save(path, GOOD)

            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(read_json(path)["owner_id"], "U012ABCDEF")


if __name__ == "__main__":
    unittest.main()
