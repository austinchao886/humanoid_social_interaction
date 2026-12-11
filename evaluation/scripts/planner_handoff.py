"""Evaluate streamed stand, native approach, and streamed wave in one session."""

import csv

from evaluation.scripts.planner_approach import HOLD_S, HIGH_M, LOW_M, SPEED_TOLERANCE_M_S


STAND_S = 2.0
RETURN_STAND_S = 2.0
WAVE_S = 6.0
RECOVER_S = 2.0


def settled(sample):
    return sample["both_feet_supported"] and sample["pelvis_speed_m_s"] <= SPEED_TOLERANCE_M_S


def confirmed_transitions(native_rows, arrivals, poses):
    """Join the controller's motion labels to observed simulation receipt times."""
    native = {int(row["index"]): row for row in native_rows}
    transitions = []
    last = object()
    for index, sample_index in arrivals:
        row = native.get(index, {})
        label = row.get("motion_name")
        if label == last:
            continue
        last = label
        sample = poses[sample_index]
        transitions.append({
            "native_index": index,
            "source": label,
            "native_log_time_ms": float(row["time_ms"]) if "time_ms" in row else None,
            "observed_s": sample["time_s"],
            "physics_time_s": sample["physics_time_s"],
            "distance_m": sample["distance_m"],
            "pelvis_speed_m_s": sample["pelvis_speed_m_s"],
            "both_feet_supported": bool(sample["both_feet_supported"]),
            "right_wrist_height_m": sample["right_wrist_height_m"],
        })
    return transitions


def score_wave(samples):
    if len(samples) < 3:
        return None

    import numpy as np

    from evaluation.scripts.inspect_trial import wave_scores

    return wave_scores(
        np.asarray([s["time_s"] for s in samples]),
        np.asarray([s["right_wrist_side_m"] for s in samples]),
        np.asarray([s["right_wrist_height_m"] for s in samples]),
    )


class RoundTrip:
    def __init__(self, physics, tracker, policy, telemetry):
        self.physics = physics
        self.tracker = tracker
        self.policy = policy
        self.telemetry = telemetry
        self.tick = 0
        self.stand_start = None
        self.planner_s = None
        self.return_s = None
        self.dwell_start = None
        self.arrivals = []
        self.samples = []
        self.requests = {}
        self.return_enabled = False
        self.recovery_start = None

    def observe(self, sample, state, idle):
        import msgpack

        while self.telemetry.poll(0):
            packet = msgpack.unpackb(self.telemetry.recv()[len(b"g1_debug"):], raw=False)
            self.arrivals.append((packet["index"], len(self.samples)))
        sample["right_wrist_side_m"] = float(
            (state.wrists["right"] - state.torso_position) @ state.torso_rotation[:, 1]
        )
        sample["right_wrist_height_m"] = float(state.wrists["right"][2] - state.shoulders["right"][2])
        self.samples.append(sample)
        if self.planner_s is None:
            if self.tick >= self.policy.warmup_ticks and settled(sample):
                if self.stand_start is None:
                    self.stand_start = sample["time_s"]
            else:
                self.stand_start = None
        if self.return_s is None and self.planner_s is not None:
            if idle and settled(sample) and LOW_M <= sample["distance_m"] <= HIGH_M:
                if self.dwell_start is None:
                    self.dwell_start = sample["time_s"]
            else:
                self.dwell_start = None

        if self.return_s is not None and sample["time_s"] >= self.return_s + RETURN_STAND_S + WAVE_S:
            if not settled(sample):
                self.recovery_start = None
            elif self.recovery_start is None:
                self.recovery_start = sample["time_s"]

    def finished(self, time_s):
        if self.recovery_start is None:
            return False
        recovery_deadline = self.return_s + RETURN_STAND_S + WAVE_S + RECOVER_S
        return time_s >= max(recovery_deadline, self.recovery_start + .5) - 1e-9

    def skill(self, time_s):
        if self.planner_s is None:
            return "wait_neutral"
        if self.return_s is None:
            return "planner"
        elapsed = round(time_s - self.return_s, 9)
        if RETURN_STAND_S <= elapsed < RETURN_STAND_S + WAVE_S:
            return "wave_greet"
        return "wait_neutral"

    def control(self, sample, state, advance):
        """Publish policy windows or let the shared planner loop issue navigation."""
        time_s = sample["time_s"]
        if self.planner_s is None and self.stand_start is not None and time_s - self.stand_start >= STAND_S - 1e-9:
            self.planner_s = time_s
            self.requests["planner"] = time_s
        if self.planner_s is not None and self.return_s is None:
            if self.dwell_start is None or time_s - self.dwell_start < HOLD_S - 1e-9:
                if time_s - self.planner_s < 0.16 - 1e-9:
                    self.tracker.request_planner()
                return True
            self.return_s = time_s
            self.requests["stream"] = time_s
            self.tracker.enable_streaming(advance)
            self.return_enabled = True
            state = self.physics.read_state()
        if self.tick < self.policy.warmup_ticks:
            reference = self.policy.warmup(self.tick, state.root_pose, state.joints)
        else:
            reference = self.policy.step(
                skill=self.skill(time_s),
                joints=state.joints,
                joint_velocities=state.joint_velocities,
                root_pose=state.root_pose,
                root_velocity=state.root_velocity,
                visitor_xy=(state.visitor.x_m, state.visitor.y_m),
                torso_yaw=state.torso_yaw,
                observation_time_s=state.physics_time_s,
            )
        window = reference.trajectory_window(self.physics.names)
        if window is not None:
            self.tracker.send_reference(window)
        self.tick += 1
        return False

    def report(self, out, metrics):
        from common.scripts.json_files import write_json

        with (out / "controller/motion_name.csv").open() as stream:
            transitions = confirmed_transitions(csv.DictReader(stream), self.arrivals, self.samples)
        with (out / "native_receipts.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("native_index", "observed_simulation_s"))
            writer.writerows((index, self.samples[i]["time_s"]) for index, i in self.arrivals)

        def source_at(time_s):
            return next((row["source"] for row in reversed(transitions) if row["observed_s"] <= time_s), None)

        planner_s, return_s = self.planner_s, self.return_s
        planner = next((row for row in transitions if row["source"] == "planner_motion"
                        and planner_s is not None and row["observed_s"] >= planner_s), None)
        resumed = next((row for row in transitions if row["source"] == "streamed"
                        and return_s is not None and row["observed_s"] >= return_s), None)
        failures = list(metrics["failures"])
        if planner is None or not self.source_covers(
            transitions, self.stand_start, planner_s - .001, "streamed", source_at
        ):
            failures.append("model_to_planner_not_confirmed")
        if not self.return_enabled or resumed is None or source_at(return_s - .001) != "planner_motion":
            failures.append("planner_to_model_not_confirmed")
        planner_end = self.samples[-1]["time_s"] if return_s is None else return_s - .001
        if planner is None or not self.source_covers(
            transitions, planner["observed_s"], planner_end, "planner_motion", source_at
        ):
            failures.append("continuous_planner_source_not_confirmed")

        approach_travel = None
        if planner is not None:
            end = next((s for s in self.samples if s["time_s"] == self.dwell_start), None)
            if end is None:
                planner_samples = [s for s in self.samples if planner["observed_s"] <= s["time_s"] <= planner_end]
                end = min(planner_samples, key=lambda s: s["distance_m"], default=None)
            if end is not None:
                approach_travel = planner["distance_m"] - end["distance_m"]
        if approach_travel is None or approach_travel < .8:
            failures.append("planner_approach_not_measured")

        wave = None
        recovered = False
        if resumed is not None:
            wave_start = return_s + RETURN_STAND_S
            wave_end = wave_start + WAVE_S
            end = self.samples[-1]["time_s"]
            wave_rows = [s for s in self.samples if wave_start <= s["time_s"] < wave_end]
            wave = score_wave(wave_rows)
            before_wave = [s for s in self.samples if wave_start - .5 <= s["time_s"] < wave_start]
            after_wave = [s for s in self.samples if end - .5 <= s["time_s"] <= end]
            recovered = (
                end >= wave_end + RECOVER_S - .001 and bool(before_wave) and bool(after_wave)
                and all(map(settled, before_wave + after_wave))
                and self.source_covers(transitions, wave_start - .5, end, "streamed", source_at)
            )
        if not wave or wave["complete_cycles"] < 1 or wave["raised_fraction"] < .5:
            failures.append("wave_not_measured")
        if not recovered:
            failures.append("streamed_standing_not_measured")
        result = {
            **metrics, "passed": not failures, "failures": failures, "requests_s": self.requests,
            "switches": {"to_planner": planner, "to_stream": resumed},
            "source_transitions": transitions, "planner_closing_distance_m": approach_travel,
            "wave": wave, "recovered": recovered,
        }
        write_json(out / "handoff_metrics.json", result, indent=2)
        return result

    def source_covers(self, transitions, start, end, label, source_at):
        nearby = [(index, self.samples[i]["time_s"]) for index, i in self.arrivals
                  if start - .1 <= self.samples[i]["time_s"] <= end + .1]
        probes = [start, *(t for _, t in nearby if start <= t <= end), end]
        return (
            bool(nearby) and nearby[0][1] <= start + .1 and nearby[-1][1] >= end - .1
            and all(b - a <= .1 for a, b in zip(probes, probes[1:]))
            and all(b == a + 1 for (a, _), (b, _) in zip(nearby, nearby[1:]))
            and source_at(start) == label
            and all(row["source"] == label for row in transitions if start < row["observed_s"] <= end)
        )
