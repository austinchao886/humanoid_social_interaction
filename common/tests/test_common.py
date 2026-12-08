"""Check the shared helpers and that common stays independent of every workspace module."""
import ast
import json
from pathlib import Path
import tempfile
import unittest

from common.scripts.config import read_yaml_config
from common.scripts.json_files import read_json, write_json
from common.scripts.workspace import WORKSPACE_ROOT

COMMON = Path(__file__).resolve().parents[1]
WORKSPACE_MODULES = {"data_collection", "motion_models", "teleoperation", "robot_control", "execution_backend", "evaluation"}


class CommonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_workspace_root_holds_the_architecture_guide(self):
        self.assertTrue((WORKSPACE_ROOT / "ARCHITECTURE.md").is_file())

    def test_yaml_reader_requires_a_mapping(self):
        path = self.folder / "settings.yaml"
        path.write_text("- not\n- a mapping\n")

        with self.assertRaisesRegex(ValueError, "Expected a YAML mapping"):
            read_yaml_config(str(path))

    def test_yaml_reader_names_the_invalid_file(self):
        path = self.folder / "broken.yaml"
        path.write_text("key: [unclosed\n")

        with self.assertRaisesRegex(ValueError, "broken.yaml"):
            read_yaml_config(path)

    def test_atomic_json_write_leaves_no_temporary_file(self):
        path = self.folder / "phase.json"

        write_json(path, {"phase": "warmup"}, atomic=True)

        self.assertEqual(read_json(path), {"phase": "warmup"})
        self.assertEqual([p.name for p in self.folder.iterdir()], ["phase.json"])

    def test_json_refuses_nonfinite_numbers(self):
        with self.assertRaises(ValueError):
            write_json(self.folder / "bad.json", {"value": float("nan")})

        path = self.folder / "nan.json"
        path.write_text(json.dumps({"value": float("nan")}))
        self.assertTrue(read_json(path)["value"] != read_json(path)["value"])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            read_json(path, reject_nonfinite=True)

    def test_common_imports_no_workspace_module(self):
        imported = set()
        for source in COMMON.rglob("*.py"):
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                if isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])

        self.assertEqual(imported & WORKSPACE_MODULES, set())


if __name__ == "__main__":
    unittest.main()
