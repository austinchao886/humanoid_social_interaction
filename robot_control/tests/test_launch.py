import json
import os
import pathlib
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import yaml

from execution_backend.sim.scripts import runtime
from robot_control.sonic.scripts import launch as launcher
from robot_control.sonic.scripts.config import BOOTSTRAP_FILES

MODULE_ROOT = pathlib.Path(__file__).resolve().parents[1]


class FakeDocker:
    """Record requests and return fixture responses without executing Docker."""

    def __init__(self, container=None, image_id=None):
        self.calls = []
        self.container = container
        self.image_id = image_id

    def __call__(self, command, **options):
        self.calls.append((command, options))
        stdout = ""
        exit_code = 0
        if command[:3] == ["docker", "image", "inspect"]:
            stdout = json.dumps([{"Id": self.image_id}])
        elif command[:3] == ["docker", "ps", "-a"]:
            stdout = "sonic_tracker\n" if self.container else ""
        elif command[:2] == ["docker", "inspect"]:
            stdout = json.dumps([self.container])
        elif "/usr/bin/flock" in command:
            stdout = f"operator:x:{os.getuid()}:{os.getgid()}::/home/operator:/bin/bash"
        elif command[:2] == ["docker", "exec"]:
            exit_code = 7
        return types.SimpleNamespace(returncode=exit_code, stdout=stdout, stderr="")


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="control test ")
        self.root = pathlib.Path(self.temporary_directory.name)
        for rel in [
            "execution_backend/sim/config/config.yaml",
            "robot_control/sonic/config/config.yaml",
            "docker/config/config.yaml",
        ]:
            source = MODULE_ROOT.parent / rel
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        profiles = yaml.safe_load((self.root / "docker/config/config.yaml").read_text())
        self.image = profiles["sonic"]["image_id"]
        sonic_path = self.root / "robot_control/sonic/config/config.yaml"
        sonic = yaml.safe_load(sonic_path.read_text())
        # Exercise the unconfigured case without depending on the deployed default.
        sonic["bootstrap_motion_root"] = None
        sonic_path.write_text(yaml.safe_dump(sonic))
        dependency_root = self.root / sonic["dependency_root"]
        for key in ["executable", "encoder", "decoder", "observation_config"]:
            file_path = dependency_root / sonic[key]
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text("test fixture")
            file_path.chmod(0o755 if key == "executable" else 0o644)
        (self.root / "execution_backend/sim/cyclonedds.xml").write_text("<CycloneDDS/>")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def loaded(self, bootstrap=False):
        override = None
        if bootstrap:
            override = "execution_backend/sim/runtime/bootstrap"
            file_path = self.root / override / "standing"
            file_path.mkdir(parents=True, exist_ok=True)
            for n in BOOTSTRAP_FILES:
                (file_path / n).write_text("fixture")
        return launcher.load_configuration(self.root, bootstrap_override=override)

    def fake(self, configuration):
        return FakeDocker(image_id=configuration["runtime"]["image_id"])

    def owned(self, configuration, running=True):
        return {
            "Image": self.image,
            "HostConfig": {"NetworkMode": "none"},
            "Config": {
                "Labels": {runtime.WORKSPACE_LABEL: str(self.root.resolve())},
                "Env": runtime.x11_environment(configuration["runtime"]),
            },
            "Mounts": [
                {"Type": "bind", "Source": host_path, "Destination": container_path}
                for host_path, container_path in runtime.workspace_mounts(
                    configuration["root"], configuration["runtime"]
                )
            ] + [
                {"Type": "bind", "Source": source, "Destination": destination, "RW": False}
                for source, destination in runtime.x11_mounts(configuration["runtime"])
            ],
            "State": {"Running": running},
        }

    def test_check_read_only_and_reports_pending(self):
        configuration = self.loaded()
        docker_runner = self.fake(configuration)
        before = sorted(str(file_path) for file_path in self.root.rglob("*"))
        result = launcher.check_configuration(configuration, docker_runner)
        self.assertEqual(result["status"], "pending_backend")
        self.assertEqual(
            before, sorted(str(file_path) for file_path in self.root.rglob("*"))
        )
        self.assertTrue(
            all(
                command[:3] in [["docker", "image", "inspect"], ["docker", "ps", "-a"]]
                for command, options in docker_runner.calls
            )
        )

    def test_config_ready_when_bootstrap_supplied(self):
        configuration = self.loaded(True)
        result = launcher.check_configuration(configuration, self.fake(configuration))
        self.assertEqual(result["status"], "configuration_valid")

    def test_start_rejects_missing_bootstrap_before_mutation(self):
        configuration = self.loaded()
        docker_runner = self.fake(configuration)
        with self.assertRaises(ValueError):
            launcher.start_controller(configuration, docker_runner, interactive=True)
        self.assertEqual(docker_runner.calls, [])

    def test_start_requires_terminal(self):
        configuration = self.loaded(True)
        docker_runner = self.fake(configuration)
        with self.assertRaises(ValueError):
            launcher.start_controller(configuration, docker_runner, interactive=False)
        self.assertEqual(docker_runner.calls, [])

    def test_new_runtime_created_only_on_start(self):
        configuration = self.loaded(True)
        docker_runner = self.fake(configuration)
        self.assertEqual(
            launcher.start_controller(configuration, docker_runner, interactive=True), 7
        )
        calls = [command for command, options in docker_runner.calls]
        self.assertEqual(sum(command[:2] == ["docker", "run"] for command in calls), 1)
        create_command = next(
            command for command in calls if command[:2] == ["docker", "run"]
        )
        self.assertIn(
            f"HUMANOID_SONIC_VENV={configuration['runtime']['virtual_env']}",
            create_command,
        )
        exec_command = calls[-1]
        self.assertEqual(exec_command[:3], ["docker", "exec", "-it"])
        self.assertIn(
            configuration["runtime"]["workdir"]
            + "/"
            + str(
                configuration["paths"]["executable"].relative_to(configuration["root"])
            ),
            exec_command,
        )
        self.assertEqual(docker_runner.calls[-1][1], {})

    def test_reuse_owned_container(self):
        configuration = self.loaded(True)
        docker_runner = FakeDocker(self.owned(configuration), self.image)
        launcher.start_controller(configuration, docker_runner, True)
        self.assertFalse(
            any(
                command[:2] in [["docker", "run"], ["docker", "start"]]
                for command, options in docker_runner.calls
            )
        )

    def test_desktop_mounts_and_gui_use_the_controller_container(self):
        configuration = self.loaded()
        profile = configuration["runtime"]
        create = runtime.build_create_command(self.root, profile)
        self.assertIn("type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly", create)
        self.assertIn(f"type=bind,src={profile['x11']['authority']},dst=/tmp/host.xauth,readonly", create)
        self.assertIn(f"DISPLAY={profile['x11']['display']}", create)

        container = self.owned(configuration)
        runner = FakeDocker(container, self.image)
        runtime.enter_shell(self.root, runner, mujoco_gui=True)
        command = runner.calls[-1][0]
        self.assertEqual(command[:2], ["docker", "exec"])
        self.assertEqual(command[-5:], ["sonic_tracker", "/opt/sonic-teleop/bin/python3",
                                        "-m", "execution_backend.sim.scripts.simulator", "--gui"])

        container["Mounts"] = [m for m in container["Mounts"] if m["Destination"] != "/tmp/.X11-unix"]
        with self.assertRaisesRegex(ValueError, "X11"):
            runtime.enter_shell(self.root, runner)

    def test_resume_stopped_owned_container(self):
        configuration = self.loaded(True)
        docker_runner = FakeDocker(self.owned(configuration, False), self.image)
        launcher.start_controller(configuration, docker_runner, True)
        self.assertTrue(
            any(
                command[:2] == ["docker", "start"]
                for command, options in docker_runner.calls
            )
        )

    def test_refuse_unrelated_container(self):
        configuration = self.loaded(True)
        container = self.owned(configuration)
        container["Config"]["Labels"] = {}
        docker_runner = FakeDocker(container, self.image)
        with self.assertRaises(ValueError):
            launcher.start_controller(configuration, docker_runner, True)
        self.assertFalse(
            any(
                command[:2] == ["docker", "exec"]
                for command, options in docker_runner.calls
            )
        )

    def test_image_tag_drift_rejected(self):
        configuration = self.loaded(True)
        docker_runner = FakeDocker(image_id="sha256:" + "0" * 64)
        self.assertEqual(
            launcher.check_configuration(configuration, docker_runner)["status"],
            "failed",
        )

    def test_backend_owns_domain_and_topics(self):
        file_path = self.root / "execution_backend/sim/config/config.yaml"
        backend = yaml.safe_load(file_path.read_text())
        backend["dds"]["domain"] = 91
        backend["dds"]["lowcmd_topic"] = "rt/test/lowcmd"
        file_path.write_text(yaml.safe_dump(backend))
        configuration = self.loaded()
        self.assertEqual(
            launcher.build_controller_environment(configuration)["SONIC_DDS_DOMAIN"],
            "91",
        )
        self.assertEqual(
            launcher.build_controller_environment(configuration)["SONIC_LOWCMD_TOPIC"],
            "rt/test/lowcmd",
        )

    def test_real_mode_rejected(self):
        file_path = self.root / "execution_backend/sim/config/config.yaml"
        backend = yaml.safe_load(file_path.read_text())
        backend["mode"] = "real"
        file_path.write_text(yaml.safe_dump(backend))
        with self.assertRaises(ValueError):
            self.loaded()

    def test_invalid_yaml_reports_the_config_path(self):
        override = self.root / "custom-sonic.yaml"
        override.write_text("reference_stream: [")

        with self.assertRaisesRegex(ValueError, "Invalid YAML.*custom-sonic"):
            launcher.load_configuration(self.root, sonic_path=override)

    def test_empty_backend_config_reports_the_config_path(self):
        override = self.root / "custom-backend.yaml"
        override.write_text("# No settings yet")

        with self.assertRaisesRegex(
            ValueError, "Expected a YAML mapping.*custom-backend"
        ):
            launcher.load_configuration(self.root, backend_path=override)

    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            launcher.load_configuration(self.root, bootstrap_override="../outside")

    def test_configured_reference_root_reaches_native_command(self):
        ready = self.loaded(bootstrap=True)
        sonic_path = self.root / "robot_control/sonic/config/config.yaml"
        sonic = yaml.safe_load(sonic_path.read_text())
        sonic["bootstrap_motion_root"] = str(ready["bootstrap"].relative_to(self.root))
        sonic_path.write_text(yaml.safe_dump(sonic))

        configuration = self.loaded()
        command = launcher.build_controller_command(configuration, "/logs")
        self.assertEqual(configuration["errors"], [])
        self.assertEqual(command[3], launcher.container_path(configuration, ready["bootstrap"]))

    def test_unconfigured_bootstrap_has_no_implicit_fallback(self):
        configuration = self.loaded()
        self.assertIsNone(configuration["bootstrap"])
        self.assertIn(
            "<backend-bootstrap-motion-root>",
            launcher.build_controller_command(configuration, "/logs"),
        )

    def test_enter_shell_reuses_container_with_shared_sim_settings(self):
        configuration = self.loaded()
        docker_runner = FakeDocker(self.owned(configuration), self.image)
        runtime.enter_shell(self.root, docker_runner)
        commands = [command for command, options in docker_runner.calls]
        self.assertFalse(any(command[1] in {"run", "start"} for command in commands))
        self.assertIn("sonic_tracker", commands[-1])
        self.assertEqual(commands[-1][-1], "/opt/sonic-teleop")
        self.assertIn('source "$1/bin/activate" && exec bash -i', commands[-1])
        self.assertIn("DDS_DOMAIN=73", commands[-1])
        self.assertIn("HUMANOID_MOTION_PROFILE=sonic", commands[-1])

        self.assertIn("HOME=/home/operator", commands[-1])
        self.assertIn("USER=operator", commands[-1])
        self.assertIn(f"{os.getuid()}:{os.getgid()}", commands[-1])

    def test_shell_without_profile_detects_docker_at_the_configured_mount(self):
        mount = "/workspace/humanoid_motion_ws"
        workspace = pathlib.Path(mount)
        with mock.patch.dict(os.environ, {"HUMANOID_MOTION_PROFILE": ""}):
            with mock.patch.object(pathlib.Path, "is_file", return_value=True):
                self.assertTrue(launcher.inside_sonic_container(workspace, mount))
                self.assertFalse(launcher.inside_sonic_container(self.root, mount))
            with mock.patch.object(pathlib.Path, "is_file", return_value=False):
                self.assertFalse(launcher.inside_sonic_container(workspace, mount))

    def test_inside_shell_runs_native_controller_with_shared_config(self):
        configuration = self.loaded(bootstrap=True)
        runner = self.fake(configuration)
        report = launcher.check_configuration(configuration, runner, in_container=True)
        self.assertEqual(report["status"], "configuration_valid")
        self.assertEqual(runner.calls, [])

        launcher.start_controller(
            configuration, runner, interactive=True, in_container=True
        )
        self.assertEqual(len(runner.calls), 1)
        command, options = runner.calls[0]
        self.assertTrue(command[0].endswith("/g1_deploy_onnx_ref"))
        self.assertEqual(options["env"]["DDS_DOMAIN"], "73")

    def test_source_safe_shell_entry(self):
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; declare -F robot_control_sonic',
                "test",
                str(MODULE_ROOT / "run_files/run.sh"),
            ],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "robot_control_sonic")


if __name__ == "__main__":
    unittest.main()
