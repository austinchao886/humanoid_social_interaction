"""Check the exhibit frame, signed turns and source groups on the invitation arc."""
import json
import unittest

import numpy as np

from evaluation.scripts.invite_semicircle import EXPERIMENT, geometry
from evaluation.scripts.score_invite_semicircle import failures


class InviteSemicircleTests(unittest.TestCase):
    def test_arc_and_center_ambiguity(self):
        recipe = json.loads((EXPERIMENT / "recipe.json").read_text())
        sources = {}
        positions = set()
        for case in recipe["cases"]:
            side = case["side"]
            start, target = geometry(case["angle_deg"], side, recipe["radius_m"])
            self.assertAlmostEqual(np.linalg.norm(start), recipe["radius_m"])
            positions.add(tuple(np.round(start, 6)))
            bearing = np.rad2deg(np.arctan2(-start[1], -start[0]))
            self.assertAlmostEqual(2 * target, abs(bearing))
            if case["angle_deg"]:
                self.assertEqual(bearing > 0, side == "left")
            sources.setdefault((case["angle_deg"], side), set()).add(case["source"])
        self.assertEqual(len(positions), 13)
        self.assertEqual(len(sources), 14)
        self.assertTrue(all(len(episodes) >= 2 for episodes in sources.values()))

    def test_wrong_direction_fails_even_with_correct_turn_magnitude(self):
        arm = dict(forearm_to_exhibit_deg=10, elbow_open_deg=165)
        metrics = dict(turn_deg=90, final_arms=dict(right=arm, left=dict(elbow_open_deg=80, forearm_to_exhibit_deg=30)), pivot="left",
                       rear_step_cm=15, rear_airborne_intervals_s=[[3,.3]], pivot_support_fraction=1,
                       pivot_max_travel_cm=5, hold_both_feet_supported=True, final_half_second_torso_range_deg=.5,
                       min_pelvis_height_m=.75, visitor_contact_ticks=0, physics_samples=1400)
        self.assertEqual(failures(dict(side="right", target_turn_deg=90), metrics), ["torso"])
