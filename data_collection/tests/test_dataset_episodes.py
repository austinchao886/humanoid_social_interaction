"""Check the measured-episode reader that Evaluation uses for posture examples."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.scripts.common.robot import G1_JOINT_NAMES
from data_collection.scripts.dataset_episodes import single_skill_measured_episodes


class DatasetEpisodeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "data/datasets/example_v1/manifest.jsonl"
        self.manifest.parent.mkdir(parents=True)

    def add_episode(self, name, skills, recovery=None):
        metadata = {
            "skill_schedule": [{"skill_id": skill} for skill in skills],
            "provenance": {"parameters": {"source_metadata": {"recovery": recovery}}},
        }
        (self.root / f"{name}.json").write_text(json.dumps(metadata))
        np.savez(self.root / f"{name}.npz", time_s=np.arange(3.0), joint_names=np.array(G1_JOINT_NAMES),
                 measured_joint_pos_rad=np.zeros((3, 29), dtype=np.float32))
        row = {"episode_id": name, "split": "train", "metadata_path": f"{name}.json", "trajectory_path": f"{name}.npz"}
        with self.manifest.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def test_keeps_only_single_skill_episodes_without_recovery(self):
        self.add_episode("wave", ["wave_greet"])
        self.add_episode("wave_recovery", ["wave_greet"], recovery={"start_s": 3.5})
        self.add_episode("switch", ["wave_greet", "beckon"])

        episodes = list(single_skill_measured_episodes("example_v1", self.root))

        self.assertEqual([episode.episode_id for episode in episodes], ["wave"])
        self.assertEqual(episodes[0].skill_id, "wave_greet")
        self.assertEqual(episodes[0].joint_names, tuple(G1_JOINT_NAMES))
        self.assertEqual(episodes[0].joint_pos_rad.shape, (3, 29))

    def test_rejects_paths_outside_the_data_root(self):
        self.manifest.write_text(json.dumps({"split": "train", "metadata_path": "../outside.json",
                                             "trajectory_path": "x.npz"}) + "\n")

        with self.assertRaisesRegex(ValueError, "escapes root"):
            list(single_skill_measured_episodes("example_v1", self.root))


if __name__ == "__main__":
    unittest.main()
