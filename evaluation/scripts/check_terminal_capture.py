"""Verify learner handover and the Native Teacher's final approach from recorded physics."""

import json

import numpy as np

from evaluation.scripts.forward_landings import forward_landings


def audit(raw, scene):
    event = json.loads((raw / "intervention.json").read_text())
    metrics = json.loads((raw / "metrics.json").read_text())
    handoff = metrics["planner_s"]
    with np.load(raw / "physics.npz") as z:
        t = z["time_s"]
        delta = z["visitor_xy_yaw"][:, :2] - z["qpos"][:, :2]
        gap = np.linalg.norm(delta, axis=1)
        steps = forward_landings(z, scene)["events"]
        assert not np.any(z["contact"])
    request = event["request_s"]
    request_gap = float(np.interp(request, t, gap))
    confirmed_gap = float(np.interp(handoff, t, gap))
    np.testing.assert_allclose(
        [gap[0], request_gap], [2.0, event["request_gap_m"]], atol=1e-6
    )
    assert 1.05 <= request_gap <= 1.32 and abs(event["pre_speed_m_s"]) <= 0.035
    assert 0 <= handoff - request < 0.2 and abs(request_gap - confirmed_gap) <= 0.03
    last = t >= t[-1] - 2
    speed = (np.interp(t - 0.4, t, gap) - gap) / 0.4
    teacher_steps = [
        e
        for e in steps
        if e["time_s"] - e["airborne_s"] >= handoff and e["forward_m"] >= 0.03
    ]
    learner_steps = [
        e for e in steps if e["time_s"] < request and e["forward_m"] >= 0.03
    ]
    np.testing.assert_allclose(
        [e["time_s"] for e in learner_steps],
        [e["time_s"] for e in event["learner_landings"]],
        atol=1e-6,
    )
    peak = float(np.max(speed[t >= handoff + 0.4]))
    final = float(np.percentile(np.abs(speed[last]), 95))
    result = dict(
        confirmed_gap_m=confirmed_gap,
        learner_forward_steps=len(learner_steps),
        teacher_forward_steps=len(teacher_steps),
        teacher_landings=teacher_steps,
        peak_teacher_closing_m_s=peak,
        final_closing_abs_p95_m_s=final,
        tight_hold=bool(np.all(np.abs(gap[last] - 0.9) <= 0.05)),
    )
    result["admitted"] = bool(
        metrics["behavior_passed"]
        and learner_steps
        and 1 <= len(teacher_steps) <= 2
        and result["tight_hold"]
        and peak >= max(0.06, final + 0.04)
    )
    return result
