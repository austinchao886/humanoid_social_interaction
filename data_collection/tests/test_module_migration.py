import contextlib
import io
import json
import pathlib
import unittest

from data_collection.scripts.processing import migrate_data_collection as module_migration
from data_collection.tests import test_wave_converter as pilot
from data_collection.scripts.validation import validate_selection as selection

ROOT = pathlib.Path(__file__).resolve().parents[1]


class ModuleMigrationTests(unittest.TestCase):
    def test_synthetic_module_migration_and_resume(self):
        fixture = pilot.WaveConverterTests()
        fixture.setUp()
        try:
            for arrays in fixture.arrays.values():
                arrays["shoulder_height_wave_mask"] = ("|b1", (3,), [True] * 3)
            fixture.save_source()
            old = fixture.root / "old"
            collection = old / "data/processed/wave_greet/wave_smoke_v1"
            collection.parent.mkdir(parents=True)
            fixture.source_directory.rename(collection)
            raw = old / "data/raw/pico/session/tracking.txt"
            raw.parent.mkdir(parents=True)
            raw.write_text("untouched source")
            ds = old / "data/datasets/test"
            ds.mkdir(parents=True)
            row = fixture.rows[0]
            (ds / "manifest.jsonl").write_text(
                json.dumps(
                    {
                        "episode_id": row["episode_id"],
                        "trajectory_path": "data/processed/wave_greet/wave_smoke_v1/"
                        + row["trajectory_path"],
                        "trajectory_sha256": row["trajectory_sha256"],
                        "split": "train",
                    }
                )
            )
            target = fixture.root / "new"
            (target / "data").mkdir(parents=True)
            (target / "data/skills.json").write_bytes(
                fixture.registry_path.read_bytes()
            )

            with contextlib.redirect_stdout(io.StringIO()):
                report = module_migration.migrate(old, target)
            self.assertTrue(report["source_files_unchanged"])
            self.assertEqual(report["raw_files"], 1)
            self.assertEqual(
                (target / "data/raw/pico/session/tracking.txt").read_bytes(),
                raw.read_bytes(),
            )
            self.assertEqual(report["collections"][0]["episodes"], 2)
            with contextlib.redirect_stdout(io.StringIO()):
                report2 = module_migration.migrate(old, target)
            self.assertEqual(report2["collections"][0]["status"], "previously_migrated")
            self.assertEqual(report["datasets"], report2["datasets"])
            checked = selection.validate(target / "data/datasets/test", target, True)
            self.assertEqual(checked["status"], "passed", checked)
            manifest = target / "data/datasets/test/manifest.jsonl"
            row = json.loads(manifest.read_text())
            row["trajectory_sha256"] = "0" * 64
            manifest.write_text(json.dumps(row) + "\n")
            self.assertEqual(
                selection.validate(target / "data/datasets/test", target, True)[
                    "status"
                ],
                "failed",
            )
        finally:
            fixture.tearDown()


if __name__ == "__main__":
    unittest.main()
