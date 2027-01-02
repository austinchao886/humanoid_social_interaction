"""Event-driven reception in the rear-stand aisle with one continuous simulated G1."""
import math

from evaluation.scripts.planner_lead import ExhibitSequence
from evaluation.scripts.visitor_following import VisitorFollower


OPENING = (
    (0., "wait_neutral", "wait"),
    (2.4, "wave_greet", "greet"),
    (8., "beckon", "call"),
    (14., "wait_neutral", "rest"),
    (16., "approach_visitor", "approach"),
)
FOLLOWING = (
    ("approach_settled", "offer_handshake"),
    ("offer", "retract_hand"),
    ("retraction", "invite_to_exhibit"),
    ("invitation", "lead_to_exhibit"),
    ("settled", "present_exhibit"),
    ("presentation", "wave_goodbye"),
    ("goodbye", "wait_neutral"),
)
STANDING = {"greet": "wave_greet", "call": "beckon", "offer": "offer_handshake",
            "retract": "retract_hand", "goodbye": "wave_goodbye"}


def validate_reception(settings):
    from evaluation.scripts.scenarios import validate_visitor

    expected = [dict(time_s=t, skill=s) for t, s, _ in OPENING]
    expected.extend(dict(after=a, skill=s) for a, s in FOLLOWING)
    cfg = settings["reception"]
    keys = {"max_speed_m_s", "min_speed_m_s", "distance_gain_s_inv", "braking_horizon_s", "stop_buffer_m"}
    if (settings.get("skills") != expected or settings.get("exhibit_sequence") != "warmup"
            or settings.get("duration_s", 0) < 75 or not isinstance(cfg, dict) or set(cfg) != keys
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in cfg.values())
            or cfg["min_speed_m_s"] > cfg["max_speed_m_s"]):
        raise ValueError("Expected a complete reception schedule with valid approach limits")
    visitor = settings["visitor"]
    if not all(visitor.get(key) for key in ("position_keyframes_m", "departure_keyframes_m", "departure_yaw_deg")):
        raise ValueError("Supply visitor following and departure paths")
    departure = dict(position_xy_m=visitor["position_keyframes_m"][-1][1:],
                     position_keyframes_m=visitor["departure_keyframes_m"],
                     yaw_keyframes_deg=visitor["departure_yaw_deg"])
    validate_visitor(departure, 8.)
    if departure["yaw_keyframes_deg"][0][1] != visitor["yaw_keyframes_deg"][-1][1]:
        raise ValueError("Visitor departure must start at the last following heading")
    return expected


class Reception(ExhibitSequence):
    def __init__(self, settings, spot, heading, yaw):
        super().__init__(settings["planner_lead"], spot, heading, yaw, first="wait")
        # The shared runner transforms world directions to SONIC's current handover frame.
        self.follower = VisitorFollower(0., settings["reception"])
        self.invite_start = None
        self.goodbye_start = None
        self.near_since = None
        self.opening_index = 0

    def approach(self, t, state, visitor, supported):
        command = self.follower.command(t, state.root_pose[:2], state.root_velocity[:2],
                                        visitor, state.torso_yaw)
        dx, dy = visitor[0] - state.root_pose[0], visitor[1] - state.root_pose[1]
        error = math.remainder(math.atan2(dy, dx) - state.torso_yaw, math.tau)
        if (self.follower.walking or not supported or not .8 <= math.hypot(dx, dy) <= 1.
                or math.hypot(*state.root_velocity[:2]) > .12 or abs(error) > math.radians(15)):
            self.near_since = None
        elif self.near_since is None:
            self.near_since = t
        elif t - self.near_since >= .5:
            self.enter("ready", t)
            return None
        return command

    def control(self, t, state, yaw, supported):
        visitor = (state.visitor.x_m, state.visitor.y_m)
        if self.opening_index + 1 < len(OPENING):
            start, _, phase = OPENING[self.opening_index + 1]
            if t < start:
                return None
            self.opening_index += 1
            self.enter(phase, t)
            if phase != "approach":
                return None
        if self.phase == "approach":
            return self.approach(t, state, visitor, supported)
        age = t - self.since
        if self.phase == "ready" and not self.warming:
            self.enter("offer", t)
        elif self.phase == "offer" and age >= 3.8:
            self.enter("retract", t)
        elif self.phase == "retract" and age >= 2.6:
            self.invite_start = t
            self.enter("invite", t)
        elif self.phase == "finish" and age >= 1.6:
            self.goodbye_start = t
            self.enter("goodbye", t)
        elif self.phase == "goodbye" and age >= 8.:
            self.enter("end", t)
        if self.phase in {"ready", "offer", "retract", "goodbye", "end"}:
            return None
        return super().update(t, state.root_pose[:2], visitor, yaw)


def transitions(times, wrists, joints, events):
    """Peak displacements over four 5 ms steps around each phase change."""
    import numpy as np

    if (len(times) < 5 or not np.allclose(np.diff(times), .005)
            or len(times) != len(wrists) or len(times) != len(joints)):
        raise ValueError("Expected synchronized, uninterrupted 200 Hz measurements")
    wrist_steps = np.linalg.norm(wrists[4:] - wrists[:-4], axis=2).max(axis=1)
    joint_steps = np.abs(joints[4:] - joints[:-4]).max(axis=1)
    results = []
    for event in events[1:]:
        switch = event["time_s"]
        window = (times[:-4] >= switch - .2) & (times[4:] <= switch + .6)
        if not np.any(window):
            raise ValueError("Transition outside measured trace")
        results.append(dict(**event, wrist_step_cm=100 * float(wrist_steps[window].max()),
                            joint_step_rad=float(joint_steps[window].max())))
    return results


def review(folder):
    """Join recorded phases with actual motion sources and measured wrists."""
    import numpy as np

    from common.scripts.json_files import read_json
    from evaluation.scripts.inspect_trial import beckon_scores, peaks_in_window

    trial = read_json(folder / "trial.json")
    validate_reception(trial["settings"])
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as trace:
        times, phases = trace["time_s"], trace["phase"]
        wrists = np.stack([trace[k + "_wrist_xyz_torso_m"] for k in ("left", "right")], axis=1)
        changes = transitions(times, wrists, trace["joints"], trial["events"])
        position = trace["qpos"][:, :2]
        distance = np.linalg.norm(position - trace["visitor_xy_yaw"][:, :2], axis=1)
        heights = trace["wrist_height_m"]
    result = dict(changes=changes, safety_passed=trial["safety_passed"], completed=False)
    if trial["final_phase"] != "end" or times[-1] - trial["events"][-1]["time_s"] < 1.99:
        return result
    names = [e["phase"] for e in trial["events"]]
    required = ["wait", "greet", "call", "approach", "offer", "retract", "invite", "walk",
                "present", "goodbye", "end"]
    if list(dict.fromkeys(p for p in names if p in required)) != required:
        raise ValueError("Incomplete skill sequence")
    modes = [s for s in trial["native_modes"] if s in {"streamed", "planner_motion"}]
    # Native initialization may have already selected the planner before the first stream.
    modes = modes[modes.index("streamed"):] if "streamed" in modes else []
    expected = ["streamed", "planner_motion"] * (2 + names.count("beckon")) + ["streamed"]
    result.update(completed=modes == expected, native_modes=modes, duration_s=float(times[-1]))
    for tag in ("greet", "goodbye"):
        keep = phases == tag
        side = wrists[keep, 1, 1]
        peaks = peaks_in_window(times[keep], side, .55, .055)
        result[tag] = dict(complete_cycles=max(len(peaks) - 1, 0),
                           sweep_cm=100 * float(np.ptp(side)),
                           peak_height_m=float(heights[keep, 1].max()))
    keep = phases == "call"
    result["beckon"] = beckon_scores(times[keep], wrists[keep, 0, 0], wrists[keep, 1, 0])
    result["offer_distance_m"] = float(distance[phases == "offer"][0])
    result["reach_cm"] = 100 * float(wrists[phases == "offer", 1, 0].max()
                                      - wrists[phases == "retract", 1, 0][-50:].mean())
    result["station_offset_m"] = float(np.linalg.norm(
        position[phases == "present"][0] - read_json(folder / "visit_metrics.json")["presentation_xy_m"]))
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from common.scripts.json_files import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, review(args.trial), indent=2)
