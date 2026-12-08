"""Audit the handover against the recorded learner footsteps and raw MuJoCo trace."""

import json
from pathlib import Path

import numpy as np

from evaluation.scripts.forward_landings import forward_landings


def audit(raw, scene):
    event = json.loads((raw / "intervention.json").read_text())
    metric = json.loads((raw / "metrics.json").read_text())
    with np.load(raw / "physics.npz") as z:
        t = z["time_s"]
        gap = np.linalg.norm(z["visitor_xy_yaw"][:, :2] - z["qpos"][:, :2], axis=1)
        at = event["request_s"]
        before = t < at - 1e-8
        fields = {key: z[key][before] for key in ["time_s", "visitor_xy_yaw", "qpos", "contact"]}
        count = forward_landings(fields, scene)
        steps = [entry for entry in count["events"] if entry["forward_m"] >= 0.03]
        assert 2 <= len(steps) <= 3 and count["events"][-1]["streak"] >= 2
        assert [entry["side"] for entry in steps] == [
            entry["side"] for entry in event["learner_landings"]
        ]
        for live, replay in zip(event["learner_landings"], steps):
            np.testing.assert_allclose(
                [live["time_s"], live["forward_m"]],
                [replay["time_s"], replay["forward_m"]],
                rtol=0,
                atol=1e-6,
            )
        np.testing.assert_allclose(gap[0], 2.0, atol=1e-6)
        request_gap = float(np.interp(at, t, gap))
        confirmed_gap = float(np.interp(metric["planner_s"], t, gap))
        assert 1.4 <= request_gap <= 1.8
        assert 0 <= metric["planner_s"] - at < .2 and abs(confirmed_gap - request_gap) < .03
        np.testing.assert_allclose(request_gap, event["request_gap_m"], atol=1e-6)
        assert event["pre_speed_m_s"] <= 0.035 and metric["behavior_passed"]
        assert (
            metric["in_range_phase_facing_p95_deg"] <= 15 and metric["settled_facing_p95_deg"] <= 15
        )
        return dict(
            confirmed_gap_m=confirmed_gap,
            learner_forward_steps=len(steps),
            last_learner_landing_s=steps[-1]["time_s"],
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.raw, "execution_backend/sim/scenes/g1_visitor.xml"), indent=2))
