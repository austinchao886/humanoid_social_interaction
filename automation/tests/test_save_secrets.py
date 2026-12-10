"""Check Slack secret formats and the file permissions they are saved with."""
from pathlib import Path
import stat
import tempfile
import unittest

from automation.scripts.save_secrets import save, validate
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

    def test_saved_file_is_private(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "slack.json"

            save(path, GOOD)

            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(read_json(path)["owner_id"], "U012ABCDEF")


if __name__ == "__main__":
    unittest.main()
