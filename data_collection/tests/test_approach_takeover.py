"""Exercise switch timing and the boundary between learner context and teacher labels."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires the collection runtime")
class TakeoverTests(unittest.TestCase):
    def test_only_continuous_unfulfilled_requests_trigger(self):
        import numpy as np
        from data_collection.scripts.approach_takeover import StallDetector

        detector = StallDetector({"stall_window_s": 0.20, "stall_progress_m": 0.035}, "sidestep")
        axis = np.array([0.0, 1.0])
        for t, y, phase in [
            (0.0, 0.0, "sidestep"),
            (0.10, 0.0, "track"),
            (0.25, 0.0, "sidestep"),
            (0.46, 0.08, "sidestep"),
            (0.48, 0.08, "sidestep"),
            (0.65, 0.08, "sidestep"),
        ]:
            detector.update(t, np.array([0.0, y]), phase, axis)
        self.assertIsNone(detector.trigger)
        detector.update(0.70, np.array([0.0, 0.08]), "sidestep", axis)
        self.assertAlmostEqual(detector.trigger["pre_progress_m"], 0)

    def test_native_motion_labels_bound_the_supervised_segment(self):
        import numpy as np
        from data_collection.scripts.approach_takeover import correction_segment

        times = np.arange(250) / 50.0
        names = np.where(times < 1.08, "streamed", "planner_motion")
        root = np.zeros((len(times), 3))
        root[:, 0] = np.maximum(times - 1.08, 0) * 0.2
        sim = dict(time_s=times, qpos=root, contact=np.zeros(len(times), bool))
        event = dict(request_s=1.0, phase="retreat", axis=[1.0, 0.0])
        config = dict(
            history_s=0.6, label_duration_s=2.6, teacher_step_window_s=1.5, step_m={"retreat": 0.05}
        )
        sl, m = correction_segment(sim, times, names, event, config)
        self.assertTrue(m["behavior_passed"])
        self.assertEqual(names[sl][m["first_teacher_frame"]], "planner_motion")
        self.assertEqual(names[sl][m["first_teacher_frame"] - 1], "streamed")
        names[90] = "streamed"
        with self.assertRaises(ValueError):
            correction_segment(sim, times, names, event, config)
