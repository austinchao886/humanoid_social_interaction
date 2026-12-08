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

    def test_braking_transfer_requires_retreat_progress_speed_and_gap(self):
        import numpy as np
        from data_collection.scripts.approach_takeover import BrakeDetector

        config = {
            "target_m": 0.9,
            "capture_tolerance_m": 0.16,
            "min_travel_m": 0.05,
            "min_back_speed_m_s": 0.08,
        }
        detector = BrakeDetector(config)
        axis = np.array([-1.0, 0.0])
        origin = np.zeros(2)
        for displacement, speed, gap in [(0.0, 0.12, 0.9), (0.08, -0.12, 0.9), (0.08, 0.12, 1.2)]:
            pelvis = displacement * axis
            detector.update(3.0, origin, pelvis, pelvis - gap * axis, axis, speed * axis)
            self.assertIsNone(detector.trigger)

        pelvis = 0.08 * axis
        detector.update(3.1, origin, pelvis, pelvis - 0.92 * axis, axis, 0.12 * axis)
        self.assertAlmostEqual(detector.trigger["pre_speed_m_s"], 0.12)

    def test_final_distance_alone_does_not_admit_drifting_brake(self):
        import numpy as np
        from data_collection.scripts.approach_takeover import correction_segment

        time = np.arange(250) / 50.0
        modes = np.where(time < 1.08, "streamed", "planner_motion")
        sim = {
            "time_s": time,
            "qpos": np.zeros((len(time), 3)),
            "visitor_xy_yaw": np.tile([0.9, 0.0, 0.0], (len(time), 1)),
            "contact": np.zeros(len(time), bool),
        }
        event = {"request_s": 1.0, "phase": "brake", "axis": [-1.0, 0.0]}
        config = dict(
            history_s=0.6,
            label_duration_s=2.6,
            label_until_s=4.5,
            teacher_step_window_s=1.5,
            target_m=0.9,
            settled_speed_m_s=0.06,
        )
        _, result = correction_segment(sim, time, modes, event, config)
        self.assertTrue(result["behavior_passed"])

        sim["qpos"][:, 1] = 0.08 * np.sin(2 * np.pi * time)
        _, result = correction_segment(sim, time, modes, event, config)
        self.assertAlmostEqual(result["final_gap_m"], 0.9, delta=0.01)
        self.assertFalse(result["behavior_passed"])
