import importlib.util
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("yaml"),
    "requires collection runtime",
)
class PilotTests(unittest.TestCase):
    def test_matched_families_and_held_out_geometry(self):
        import yaml
        from data_collection.scripts.approach_route import PILOT_MOTIONS, pilot_settings

        cfg = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "config/config.yaml").read_text()
        )
        seen = {}
        for family in cfg["approach_pilot"]:
            routes = [pilot_settings(cfg, family, motion) for motion in PILOT_MOTIONS]
            self.assertEqual(1, len({r["group_id"] for r in routes}))
            self.assertEqual(1, len({r["split"] for r in routes}))
            key = routes[0]["bearing_deg"], routes[0]["initial_distance_m"]
            self.assertNotIn(key, seen)
            seen[key] = routes[0]["split"]

    def test_reversal_pauses_then_returns_to_initial_position(self):
        import numpy as np
        import yaml
        from data_collection.scripts.approach_route import RouteGeometry, pilot_settings

        cfg = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "config/config.yaml").read_text()
        )
        route = pilot_settings(cfg, "g", "reverse")
        path = RouteGeometry(np.zeros(2), 0.0, route)
        mid = (route["walk_start_s"] + route["walk_end_s"]) / 2
        start, _ = path.pose(0.0)
        first, _ = path.pose(mid - 0.2)
        last, _ = path.pose(mid + 0.2)
        end, _ = path.pose(route["duration_s"])
        np.testing.assert_allclose(first, last)
        np.testing.assert_allclose(start, end)
        self.assertGreater(np.linalg.norm(first), np.linalg.norm(start))
