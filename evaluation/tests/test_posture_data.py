"""Check the scoring prerequisites used by both scripted and manual trials."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation.scripts.posture_metrics import posture_examples


class PostureDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        manifest = self.root / "data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl"
        manifest.parent.mkdir(parents=True)
        rows = []
        for skill in ("wave_greet", "beckon"):
            for split in ("train", "val"):
                name = f"{skill}_{split}"
                metadata = {
                    "skill_schedule": [{"skill_id": skill}],
                    "provenance": {"parameters": {"source_metadata": {"recovery": None}}},
                }
                (self.root / f"{name}.json").write_text(json.dumps(metadata))
                np.savez(self.root / f"{name}.npz", time_s=np.arange(10),
                         measured_joint_pos_rad=np.full((10, 29), float(skill == "beckon")))
                rows.append({"split": split, "metadata_path": f"{name}.json", "trajectory_path": f"{name}.npz"})
        manifest.write_text("\n".join(json.dumps(row) for row in rows))

    def test_complete_reference(self):
        midpoint, direction, accuracy = posture_examples(self.root)
        np.testing.assert_array_equal(midpoint, np.full(14, 0.5))
        np.testing.assert_array_equal(direction, np.ones(14))
        self.assertEqual(accuracy, {"wave_greet": 1.0, "beckon": 1.0})

    def test_reports_partial_copy(self):
        (self.root / "beckon_val.npz").unlink()
        with self.assertRaisesRegex(ValueError, r"beckon_val\.npz"):
            posture_examples(self.root)

    def test_rejects_missing_validation_samples(self):
        np.savez(self.root / "wave_greet_val.npz", time_s=np.arange(4),
                 measured_joint_pos_rad=np.zeros((4, 29)))
        with self.assertRaisesRegex(ValueError, "validation posture samples for wave_greet"):
            posture_examples(self.root)
