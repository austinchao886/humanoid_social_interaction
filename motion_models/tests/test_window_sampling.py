import unittest

import numpy as np

from motion_models.scripts.window_sampling import WindowSampler, sampling_stride, window_groups


class WindowSamplingTests(unittest.TestCase):
    def test_dense_stride_is_training_only(self):
        settings = {"sample_stride": 4, "dense_train_collections": ["native"]}
        self.assertEqual(sampling_stride(settings, "native", "train"), 1)
        self.assertEqual(sampling_stride(settings, "native", "val"), 4)
        self.assertEqual(sampling_stride(settings, "other", "train"), 4)

    def test_only_early_anchors_and_their_augmented_copies_are_startup(self):
        conditions = np.full((6, 3, 1), 2)
        times = np.array([0., 1., 2., 3.])
        groups = window_groups(conditions, times, "native", {}, {"interval_s": [1., 3.]})
        self.assertEqual(groups.tolist(), ["approach_visitor", "slow_start", "slow_start",
                                           "approach_visitor", "slow_start", "slow_start"])

    def test_takeover_pool_is_exclusive_and_each_batch_gets_exact_quotas(self):
        conditions = np.zeros((3, 3, 1))
        owners = {"forward": ["handoff"]}
        groups = window_groups(conditions, np.arange(3), "handoff", owners, None)
        labels = np.concatenate((groups, ["wave_greet"]))
        sampler = WindowSampler(labels, {"forward": 2, "wave_greet": 4}, 6, "cpu")
        self.assertEqual(labels[sampler.draw().numpy()].tolist(), ["forward"] * 2 + ["wave_greet"] * 4)
        with self.assertRaises(ValueError):
            WindowSampler(labels, {"forward": 2}, 6, "cpu")
        with self.assertRaises(ValueError):
            WindowSampler(labels, {"forward": 2, "wave_greet": 3}, 6, "cpu")
        with self.assertRaises(ValueError):
            window_groups(conditions, np.arange(3), "handoff", {**owners, "other": ["handoff"]}, None)

