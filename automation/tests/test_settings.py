"""Read automation settings and Slack secrets."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from automation.scripts.settings import CONFIG_PATH, load_secrets, load_settings, newest_codex_binary
from common.scripts.json_files import write_json


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def write_config(self, **overrides):
        text = CONFIG_PATH.read_text().replace('codex_bin: ""', "codex_bin: /opt/codex")
        for key, value in overrides.items():
            text += f"\n{key}: {value}\n"
        path = self.root / "config.yaml"
        path.write_text(text)
        return path

    def test_repository_defaults_load(self):
        settings = load_settings(self.write_config())

        self.assertEqual(settings.codex_bin, Path("/opt/codex"))
        self.assertEqual(settings.codex_sandbox, "workspace-write")
        self.assertTrue(settings.run_request_patterns[0].fullmatch(
            "bash evaluation/run_files/evaluate.sh --config a/b.yaml"))
        self.assertFalse(str(settings.repository).startswith("~"))

    def test_unsafe_sandbox_is_refused(self):
        with self.assertRaises(ValueError):
            load_settings(self.write_config(codex_sandbox="danger-full-access"))

    def test_secrets_need_every_key(self):
        path = self.root / "secrets.json"
        write_json(path, {"bot_token": "x", "app_token": "y", "owner_id": "U1"})

        with self.assertRaises(ValueError):
            load_secrets(path)

    def test_newest_codex_binary(self):
        older = self.root / ".vscode-server/extensions/openai.chatgpt-1/bin/linux-x86_64/codex"
        newer = self.root / ".vscode-server/extensions/openai.chatgpt-2/bin/linux-x86_64/codex"
        for path, stamp in ((older, 1000), (newer, 2000)):
            path.parent.mkdir(parents=True)
            path.write_text("")
            os.utime(path, (stamp, stamp))

        self.assertEqual(newest_codex_binary(self.root), newer)
        with self.assertRaises(ValueError):
            newest_codex_binary(self.root / "empty")

    def test_codex_binary_is_looked_up_on_every_call(self):
        settings = load_settings(self.write_config(codex_bin='""'))
        first = Path("/ext/openai.chatgpt-1/codex")
        second = Path("/ext/openai.chatgpt-2/codex")

        with patch("automation.scripts.settings.newest_codex_binary", side_effect=[first, second]):
            before_update = settings.codex_bin
            after_update = settings.codex_bin

        self.assertEqual(before_update, first)
        self.assertEqual(after_update, second)


if __name__ == "__main__":
    unittest.main()
