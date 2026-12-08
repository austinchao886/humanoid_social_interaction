import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest

DATA_COLLECTION = Path(__file__).resolve().parents[1]
MODEL_AND_EVALUATION = ("motion_models", "evaluation")


def imported_modules(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module


class DataCollectionBoundaryTest(unittest.TestCase):
    def test_data_collection_imports_no_model_or_evaluation_code(self):
        offenders = []
        for path in sorted((DATA_COLLECTION / "scripts").rglob("*.py")):
            for module in imported_modules(path):
                if module.split(".")[0] in MODEL_AND_EVALUATION:
                    offenders.append(f"{path.relative_to(DATA_COLLECTION)} imports {module}")
        self.assertEqual(offenders, [])


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and importlib.util.find_spec("zmq") and importlib.util.find_spec("msgpack"),
    "requires the SONIC simulation environment",
)
class ModelCaptureHooksTest(unittest.TestCase):
    def collect_with(self, settings):
        from data_collection.scripts.collect_approach import collect

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "settings.yaml").write_text(settings)
            collect(out)

    def test_takeover_capture_requires_a_learner_from_evaluation(self):
        settings = "approach_visitor:\n  takeover: {checkpoint: model.pt}\n"

        with self.assertRaisesRegex(RuntimeError, "collect_with_model.sh"):
            self.collect_with(settings)

    def test_observation_capture_requires_a_stream_from_evaluation(self):
        settings = "approach_visitor:\n  native_observation_checkpoint: model.pt\n"

        with self.assertRaisesRegex(RuntimeError, "collect_with_model.sh"):
            self.collect_with(settings)


if __name__ == "__main__":
    unittest.main()
