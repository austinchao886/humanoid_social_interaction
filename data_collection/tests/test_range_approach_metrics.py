import unittest
import numpy as np
from data_collection.scripts.range_approach_metrics import range_metrics


class RangeMetricsTests(unittest.TestCase):
    def run_case(self, moving=False, contact=False, late_turn=False):
        t = np.arange(2400) / 200
        v = 2.3 - np.clip(t / 4, 0, 1) * 0.39 if moving else np.full_like(t, 2.3)
        x = (v[-1] - 0.9) * np.clip(t / 7, 0, 1)
        zeros = np.zeros_like(t)
        sim = dict(
            time_s=t,
            qpos=np.column_stack((x, zeros, zeros + 0.8)),
            visitor_xy_yaw=np.column_stack((v, zeros, zeros)),
            torso_yaw=zeros.copy(),
            contact=np.zeros(len(t), dtype=bool),
        )
        sim["contact"][0] = contact
        if late_turn:
            sim["torso_yaw"][-1] = np.deg2rad(15.1)
        config = dict(
            duration_s=12,
            initial_distance_m=2.3,
            pilot_motion="incoming" if moving else "hold",
            speed_m_s=0.13 if moving else 0.0,
            walk_start_s=0.0,
            walk_end_s=3.9,
            motion_ramp_s=0.9,
        )
        return range_metrics(sim, config)

    def test_allows_arrival_after_the_approach_phase(self):
        for moving in (False, True):
            with self.subTest(moving=moving):
                self.assertTrue(self.run_case(moving)["behavior_passed"])

    def test_contact_or_late_heading_drift_rejects_trajectory(self):
        self.assertFalse(self.run_case(contact=True)["behavior_passed"])
        self.assertFalse(self.run_case(late_turn=True)["behavior_passed"])
