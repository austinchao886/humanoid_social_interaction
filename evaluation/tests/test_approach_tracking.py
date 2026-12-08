import unittest

import numpy as np

from evaluation.scripts.approach_tracking import tracking_series


class ApproachTrackingTests(unittest.TestCase):
    def test_distance_and_shortest_signed_yaw_use_the_actual_torso(self):
        bearing = np.deg2rad(-179)
        visitor = np.array([[0.9 * np.cos(bearing), 0.9 * np.sin(bearing), 0.0]])
        trace = dict(
            qpos=np.zeros((1, 7)),
            time_s=np.zeros(1),
            contact=np.zeros(1),
            visitor_xy_yaw=visitor,
            torso_yaw=np.deg2rad([179.0]),
        )
        np.testing.assert_allclose(tracking_series(trace), [[0.0, 0.9, 2.0, 0.0]], atol=1e-10)
