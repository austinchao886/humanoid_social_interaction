"""Check shutdown while a manual trial is running."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from evaluation.scripts import web_console


class WebConsoleTests(unittest.TestCase):
    def test_shutdown_waits_for_final_result(self):
        class TrialProcess:
            def __init__(self, folder):
                self.folder = folder

            def poll(self):
                return None

            def wait(self):
                deadline = time.monotonic() + 5
                while not (self.folder / "stop.request").exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Trial never received the stop request")
                    time.sleep(0.01)
                return 0

        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            with patch.object(web_console, "OUTPUTS", outputs):
                console = web_console.Console()
                checkpoint = console.defaults["checkpoint"]
                choices = [{"path": checkpoint, "compatible": True}]

                def launch_worker(command, **options):
                    return TrialProcess(outputs / command[-1])

                with patch.object(console, "checkpoints", return_value=choices):
                    with patch.object(web_console.subprocess, "Popen", side_effect=launch_worker):
                        trial_id = console.start(checkpoint)["id"]
                console.close()

                result = json.loads((outputs / trial_id / "result.json").read_text())
                self.assertEqual(result["phase"], "completed")
                self.assertIsNone(console.current)
                self.assertTrue(console.instance.closed)
