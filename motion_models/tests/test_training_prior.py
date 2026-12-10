"""Check how the training launcher chooses its initialization weights."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from motion_models.scripts.training_prior import resolve_prior


class TrainingPriorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.prior = self.root / "weights/initial-pose.pt"
        self.prior.parent.mkdir()
        self.prior.write_bytes(b"weights")
        self.config = self.workspace / "config.yaml"

    def test_relative_config_path_resolves_from_the_workspace(self):
        self.config.write_text("prior: ../weights/initial-pose.pt\n")

        prior = resolve_prior(self.config, workspace=self.workspace)

        self.assertEqual(prior, self.prior.resolve())

    def test_override_replaces_the_configured_prior(self):
        self.config.write_text("prior: missing.pt\n")

        prior = resolve_prior(self.config, override=str(self.prior), workspace=self.workspace)

        self.assertEqual(prior, self.prior.resolve())

    def test_missing_prior_is_reported_before_training(self):
        self.config.write_text("prior: missing.pt\n")

        with self.assertRaisesRegex(FileNotFoundError, "missing.pt"):
            resolve_prior(self.config, workspace=self.workspace)

    def test_configured_checksum_must_match(self):
        digest = hashlib.sha256(b"weights").hexdigest()
        self.config.write_text(f"prior: ../weights/initial-pose.pt\nprior_sha256: {digest}\n")
        self.assertEqual(resolve_prior(self.config, workspace=self.workspace), self.prior.resolve())

        self.prior.write_bytes(b"other weights")

        with self.assertRaisesRegex(ValueError, "does not match prior_sha256"):
            resolve_prior(self.config, workspace=self.workspace)

    def test_experiment_selects_and_verifies_its_own_prior(self):
        digest = hashlib.sha256(b"weights").hexdigest()
        self.config.write_text(f"prior: missing.pt\nexperiment_priors:\n  startup:\n"
                               f"    prior: ../weights/initial-pose.pt\n    prior_sha256: {digest}\n")
        self.assertEqual(resolve_prior(self.config, workspace=self.workspace, experiment="startup"), self.prior)
        with self.assertRaisesRegex(ValueError, "Unknown initialization profile"):
            resolve_prior(self.config, workspace=self.workspace, experiment="typo")
        self.prior.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "sha256"):
            resolve_prior(self.config, workspace=self.workspace, experiment="startup")

    def test_unset_prior_names_the_config(self):
        self.config.write_text("dataset: example\n")

        with self.assertRaisesRegex(ValueError, "set 'prior'"):
            resolve_prior(self.config, workspace=self.workspace)


if __name__ == "__main__":
    unittest.main()
