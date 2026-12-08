"""Exercise the joint-angle diagnostic with known frequencies and dropped samples."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("scipy"), "requires the telemetry analysis runtime")
class ReferenceSmoothnessTests(unittest.TestCase):
    def test_fast_band_retains_ten_hertz_component(self):
        import numpy as np
        from evaluation.scripts.reference_smoothness import band_rms

        time = np.arange(1500) / 50.0
        angles = np.radians(np.sin(2 * np.pi * 10 * time))[:, None]
        metrics = band_rms(time, angles, time)

        self.assertAlmostEqual(metrics["fast_band_deg"], 2**-0.5, delta=0.02)
        self.assertLess(metrics["gait_band_deg"], 0.02)

    def test_missing_telemetry_rejected(self):
        import numpy as np
        from evaluation.scripts.reference_smoothness import band_rms

        grid = np.arange(200) / 50.0
        time = np.delete(grid, np.arange(40, 50))
        with self.assertRaisesRegex(ValueError, "gap"):
            band_rms(time, np.zeros((len(time), 2)), grid)
