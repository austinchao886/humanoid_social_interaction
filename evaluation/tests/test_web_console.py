"""Exercise discovery, live manual skill controls, and orderly shutdown."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import yaml

from evaluation.scripts import web_console


class WebConsoleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.outputs = Path(directory.name)
        outputs_patch = patch.object(web_console, "OUTPUTS", self.outputs)
        outputs_patch.start()
        self.addCleanup(outputs_patch.stop)

    def test_discovery_assigns_validated_skills_and_caches_both_probes(self):
        console = web_console.Console()
        self.addCleanup(console.close)
        results = [Mock(stdout='["legacy", "standing"]'), Mock(stdout='["standing"]')]
        with patch.object(web_console.subprocess, "run", side_effect=results) as probe:
            choices = console.checkpoints()
            self.assertEqual(console.checkpoints(), choices)
            self.assertEqual([c["skills"] for c in choices], [web_console.GESTURES, web_console.STANDING_SKILLS])
            for call, skills in zip(probe.call_args_list, [web_console.GESTURES, web_console.STANDING_SKILLS]):
                self.assertEqual(call.args[0][-len(skills):], list(skills))
            self.assertEqual(probe.call_count, 2)

    def test_manual_controls_follow_the_running_checkpoint(self):
        console = web_console.Console()
        self.addCleanup(console.instance.close)
        for skills, initial in [(web_console.STANDING_SKILLS, "wait_neutral"), (web_console.GESTURES, "wave_greet")]:
            checkpoint = f"{initial}/checkpoint.pt"
            worker = Mock()
            worker.poll.return_value = None
            with patch.object(console, "checkpoints", return_value=[dict(path=checkpoint, compatible=True, skills=skills)]), \
                 patch.object(web_console.subprocess, "Popen", return_value=worker), \
                 patch.object(web_console.threading.Thread, "start"):
                run = console.start(checkpoint)["id"]
            folder = self.outputs / run
            settings = yaml.safe_load((folder / "settings.yaml").read_text())
            self.assertEqual(settings["standing_hand_policy"], initial == "wait_neutral")
            self.assertEqual(settings["skills"], [{"time_s": 0, "skill": initial}])
            self.assertEqual(json.loads((folder / "control.json").read_text())["skill"], initial)
            (folder / "live.json").write_text('{"time_s": 1}')
            for skill in skills:
                console.control(run, "skill", {"skill": skill})
                self.assertEqual(json.loads((folder / "control.json").read_text())["skill"], skill)
            invalid = "wait_neutral" if initial == "wave_greet" else "approach_visitor"
            with self.assertRaises(ValueError):
                console.control(run, "skill", {"skill": invalid})
            worker.poll.return_value = 0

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

        console = web_console.Console()
        checkpoint = console.defaults["checkpoint"]
        choices = [{"path": checkpoint, "compatible": True, "skills": web_console.GESTURES}]

        def launch_worker(command, **options):
            return TrialProcess(self.outputs / command[-1])

        with patch.object(console, "checkpoints", return_value=choices):
            with patch.object(web_console.subprocess, "Popen", side_effect=launch_worker):
                trial_id = console.start(checkpoint)["id"]
        console.close()

        result = json.loads((self.outputs / trial_id / "result.json").read_text())
        self.assertEqual(result["phase"], "completed")
        self.assertIsNone(console.current)
        self.assertTrue(console.instance.closed)
