"""Run the two-gesture checkpoint with measured MuJoCo feedback and native SONIC."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import count as count_from
import hashlib
import math
from pathlib import Path

import numpy as np

from execution_backend.sim.scripts.simulator import create_simulator, prepare_sim_config
from execution_backend.sim.scripts.g1_simulation import G1Simulation
from evaluation.scripts.poster_visit import POSTER_SCENES, VisitTrace
from evaluation.scripts.scenarios import CONFIG, load_settings, review_mode, visitor_position_keyframes
from evaluation.scripts.manual import ManualControls, StartupCancelled
from common.scripts.json_files import write_json
from robot_control.sonic.scripts.config import load_configuration
from robot_control.sonic.scripts.reference_stream import CONTROL_HZ
from robot_control.sonic.scripts.sim_session import open_sim_session
from common.scripts.workspace import WORKSPACE_ROOT as ROOT


def record(rows, seconds, skill, state):
    if state.lowcmd_q_rad is None:
        raise RuntimeError("No measured DDS LowCmd")
    rows["time_s"].append(seconds)
    rows["physics_time_s"].append(state.physics_time_s)
    rows["requested_skill"].append(skill)
    rows["qpos"].append(state.qpos)
    rows["torso_yaw"].append(state.torso_yaw)
    rows["joint_pos_rad"].append(state.joints)
    pose = state.visitor
    rows["visitor_xy_yaw"].append([pose.x_m, pose.y_m, pose.yaw_rad])
    rows["lowcmd_q_rad"].append(state.lowcmd_q_rad)
    for side, wrist in state.wrists.items():
        local = (wrist - state.torso_position) @ state.torso_rotation
        rows[side + "_wrist_xyz_torso_m"].append(local)
        rows[side + "_wrist_height_above_shoulder_m"].append(wrist[2] - state.shoulders[side][2])


def run_policy(physics, policy, settings, tracker, out, manual=None, signals=None):
    schedule = settings["skills"]
    visitor = settings["visitor"]
    xy = visitor["position_xy_m"]
    position_times, xs, ys = np.asarray(visitor_position_keyframes(visitor, settings["duration_s"])).T
    times, headings = np.array(settings["visitor"]["yaw_keyframes_deg"]).T
    invite_inputs = {}
    if settings.get("invite_evaluation"):
        if settings["scene"] in POSTER_SCENES:
            target = physics.model.site("poster_target").pos
        else:
            target = physics.data.body("invite_exhibit").xpos
        invite_inputs = dict(exhibit_xy=target[:2].copy())
    elif any(command["skill"] == "present_exhibit" for command in schedule):
        # The reception stand can be in a translated and rotated parent body.
        target = physics.data.site("poster_target").xpos
        invite_inputs = dict(exhibit_xy=target[:2].copy())
    rows = defaultdict(list)
    starts = []
    count = round(settings["duration_s"] * CONTROL_HZ)

    capture = None
    if "handshake_demo" in settings or settings.get("standing_hand_policy") or settings.get("invite_case"):
        from evaluation.scripts.handshake_capture import HandshakeCapture
        capture = HandshakeCapture()
        visitor_id = physics.model.geom("evaluation_visitor_proxy").id
    trace = defaultdict(list)
    geometry = None
    footprint = None
    record_footfalls = settings.get("record_footfalls", False)
    pilot = settings.get("pilot")
    probe = None
    if settings.get("paired_probe"):
        from evaluation.scripts.paired_probe import PairedProbe

        probe = PairedProbe(ROOT / settings["paired_probe"], physics.names, pilot)

    pair = None
    if settings.get("paired_start"):
        from evaluation.scripts.paired_start import PairedStart

        pair = PairedStart(physics, policy, settings, ROOT, out)
    feedback = None
    if settings.get("approach_feedback"):
        from motion_models.scripts.approach_feedback import ApproachFeedback

        if not pilot or probe or manual or schedule != [{"time_s": 0., "skill": "approach_visitor"}]:
            raise ValueError("Approach feedback requires a live, single-skill approach trial")
        mode = settings["approach_feedback"]
        feedback = ApproachFeedback(settings["approach_feedback_settings"], mode, policy, physics.names)
    period = settings.get("replan_ticks", 10)
    if period not in (10, 20):
        raise ValueError("Approach reference inference supports 10 or 20 control ticks")
    resend_cached = settings.get("resend_cached_window", True)
    if "resend_cached_window" in settings and (
        type(resend_cached) is not bool or settings.get("pelvis_yaw_study") != "model"
    ):
        raise ValueError("Cache comparison requires direct model yaw and a boolean publication mode")
    advance = physics.step if pair is None else pair.advance

    visit = VisitTrace(physics) if settings.get("scene") in POSTER_SCENES else None
    fell = False

    def advance_live():
        advance()
        if visit is not None:
            state = physics.read_state()
            visit.observe(round(state.physics_time_s - origin_time, 9), state)

    def send_and_advance(window, live=False):
        if window is not None:
            tracker.send_reference(window)
            starts.append(window["first_frame"])
        if not live or (geometry is None and not record_footfalls):
            for _ in range(physics.substeps):
                if live:
                    advance_live()
                else:
                    advance()
            return
        for _ in range(physics.substeps):
            state = physics.read_state()
            if footprint is not None:
                trace["corridor_margin_m"].append(footprint.margin(physics.data))
            if record_footfalls:
                trace["accepted_skill"].append(policy.active_skill)
            trace["time_s"].append(state.physics_time_s - origin_time)
            trace["qpos"].append(state.qpos)
            trace["torso_yaw"].append(state.torso_yaw)
            pose = state.visitor
            trace["visitor_xy_yaw"].append([pose.x_m,pose.y_m,pose.yaw_rad])
            trace["contact"].append(any(visitor_geom in (c.geom1,c.geom2) for c in physics.data.contact))
            try:
                advance_live()
            except RuntimeError as exc:
                if record_footfalls:
                    np.savez_compressed(out / "footfall_trace.npz", **trace)
                if not pilot:
                    raise
                np.savez_compressed(out / "pilot_trajectory.npz", **trace)
                write_json(out / "pilot_metrics.json", {"behavior_passed": False, "reason": str(exc),
                           "last_time_s": trace["time_s"][-1], "contact_samples": int(np.sum(trace["contact"]))})
                raise

    for tick in range(policy.warmup_ticks):
        if manual and manual.stopped():
            raise StartupCancelled()
        tracker.check_running()
        state = physics.read_state()
        send_and_advance(policy.warmup(tick, state.root_pose, state.joints).trajectory_window(physics.names))

    if pilot or record_footfalls or visit is not None:
        initial = physics.read_state()
        origin_time = initial.physics_time_s
        visitor_geom = physics.model.geom("evaluation_visitor_proxy").id
    if pilot:
        from data_collection.scripts.approach_route import RouteGeometry

        geometry = RouteGeometry(initial.root_pose[:2], initial.torso_yaw, pilot)
        if "yield_response" in pilot:
            from data_collection.scripts.yield_response import CorridorFootprint

            footprint = CorridorFootprint(physics.model, geometry.origin, geometry.velocity, visitor_geom)

    ticks = count_from() if manual else range(count)
    for tick in ticks:
        if manual and manual.stopped():
            if not rows["time_s"]:
                raise StartupCancelled()
            break
        tracker.check_running()
        seconds = tick / CONTROL_HZ
        if manual:
            skill, xy, yaw = manual.inputs(1 / CONTROL_HZ)
        else:
            if len(position_times) > 1:
                xy = (np.interp(seconds, position_times, xs), np.interp(seconds, position_times, ys))
            yaw = math.radians(np.interp(seconds, times, headings))
            skill = next(s["skill"] for s in reversed(schedule) if seconds >= s["time_s"])
        if geometry is not None:
            xy, yaw = geometry.pose(seconds)
        physics.visitor.set_pose(x_m=xy[0], y_m=xy[1], yaw_rad=yaw)
        state = physics.read_state()
        if pair and tick == pair.fork:
            pair.verify(policy, state, geometry)
        if probe is not None:
            window = probe.window(tick, policy.warmup_ticks)
        else:
            allow_replan = pair.allow_replan(tick) if pair else (tick % period == 0)
            reference = policy.step(
                skill=skill,
                joints=state.joints,
                joint_velocities=state.joint_velocities,
                root_pose=state.root_pose,
                root_velocity=state.root_velocity,
                visitor_xy=(state.visitor.x_m, state.visitor.y_m),
                torso_yaw=state.torso_yaw,
                observation_time_s=state.physics_time_s,
                allow_replan=allow_replan,
                **invite_inputs,
            )
            if feedback is not None and (pair is None or tick >= pair.fork):
                reference = feedback.update(reference, tick, state.root_pose, state.root_velocity,
                                            xy, state.torso_yaw)
            window = reference.trajectory_window(physics.names)
            if not resend_cached and not allow_replan:
                window = None
            if pair and tick == pair.fork:
                pair.record_plan(reference)
        if signals:
            current = probe.positions[min(tick, len(probe.positions)-1)] if probe else reference.pose[:29]
            signals.tick(tick, current, window, policy.warmup_ticks)
        if capture is not None:
            capture.command(tick, policy.active_skill, getattr(policy, "observation", None), tick + policy.warmup_ticks,
                            state, window, getattr(policy, "wave_observation", None))
        if visit is not None and tick == 0:
            visit.observe(0.0, state)
        try:
            send_and_advance(window, live=True)
        except RuntimeError as error:
            if visit is None or not str(error).startswith("Unstable simulated robot at "):
                raise
            fell = True
            break
        if policy.yaw_trace is not None:
            policy.yaw_trace.publication(tick, policy.warmup_ticks, window)
        state = physics.read_state()
        if capture is not None:
            capture.response(state, any(visitor_id in (c.geom1, c.geom2) for c in physics.data.contact))
        if settings.get("standing_hand_policy"):
            contacts = {c.geom2 if c.geom1 == physics.floor else c.geom1 for c in physics.data.contact
                        if physics.floor in (c.geom1, c.geom2)}
            rows["both_feet_supported"].append(physics.feet <= {physics.model.geom_bodyid[g] for g in contacts})
        record(rows, seconds, skill, state)
        rows["accepted_skill"].append(policy.active_skill)
        if manual:
            manual.update(tick, seconds, state, policy)
        if tick % 300 == 0:
            print(f"{seconds:.1f}s  {skill}", flush=True)

    if visit is not None:
        visit.save(out, fell=fell)
        if not rows["time_s"]:
            raise RuntimeError("Unstable simulated robot before the first recorded control tick")
    if capture is not None:
        capture.save(out, physics.names)
    np.savez_compressed(out / "executed_trajectory.npz", **rows, joint_names=physics.names,
                        reference_start_frames=starts)
    if pilot:
        from data_collection.scripts.pilot_metrics import pilot_metrics

        measured = {k: np.asarray(v) for k,v in trace.items()}
        np.savez_compressed(out / "pilot_trajectory.npz", **measured)
        if "yield_response" in pilot:
            from data_collection.scripts.yield_metrics import yield_metrics

            metrics = yield_metrics(measured, pilot)
            if pilot["route_id"] in settings.get("first_step", {}):
                from evaluation.scripts.first_step import first_step
                score = first_step(measured, pilot["route_id"], settings["first_step"], settings["scene"])
                write_json(out / "first_step.json", score)
        else:
            metrics = pilot_metrics(measured, pilot)
        write_json(out / "pilot_metrics.json", metrics)
        if policy.yaw_trace is not None:
            policy.yaw_trace.save(out, measured, physics.positions)
        if signals:
            signals.save(out, measured, physics.positions, physics.names)
    if record_footfalls:
        np.savez_compressed(out / "footfall_trace.npz", **trace)
    count = len(rows["time_s"])
    if manual:
        settings["skills"] = manual.schedule
        settings["duration_s"] = count / CONTROL_HZ
    summary = {"samples": count, "reference_windows_sent": len(starts), "nominal_hz": CONTROL_HZ}
    if visit is not None:
        summary["fell"] = fell
    return summary


def run(out, settings_path):
    settings = load_settings(settings_path)
    out = out.resolve()
    planner = "planner_approach" in settings
    handoff = settings.get("planner_handoff") is True
    if planner:
        from evaluation.scripts.planner_approach import measure, validate_settings

        validate_settings(settings, handoff=handoff)
    backend_path = prepare_sim_config(scene=settings["scene"], output_dir=out)
    config = load_configuration(ROOT, backend_path=backend_path,
                                bootstrap_override=str((out / "bootstrap").relative_to(ROOT)))
    if config["errors"]:
        raise ValueError(config["errors"])
    lead = "planner_lead" in settings
    if lead:
        from evaluation.scripts.planner_lead import measure_lead, native_modes, validate_lead

        validate_lead(settings)
    if planner or lead:
        with ExitStack() as stack:
            sim = create_simulator(backend_path, gui=False)
            stack.callback(sim.close)
            physics = G1Simulation(sim, out / "bootstrap/stand", CONTROL_HZ)
            tracker = stack.enter_context(open_sim_session(config, out, planner_only=not handoff))
            round_trip = None
            if handoff:
                import torch
                import zmq

                from evaluation.scripts.planner_handoff import RoundTrip
                from motion_models.scripts.standing_hands import load_standing_policy

                checkpoint = out / "bootstrap/checkpoint.pt"
                torch.manual_seed(26)
                torch.set_num_threads(1)
                policy = load_standing_policy(checkpoint, physics.names, physics.limits)
                telemetry = zmq.Context.instance().socket(zmq.SUB)
                stack.callback(telemetry.close, 0)
                telemetry.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
                telemetry.connect("tcp://127.0.0.1:5557")
                round_trip = RoundTrip(physics, tracker, policy, telemetry)
            tracker.wait_initialized(lambda: physics.step(hold=True))
            tracker.enter_control(lambda: physics.step(hold=True))
            physics.advance_for(3.5, hold=True)
            physics.wait_for_standing()
            if handoff or settings.get("exhibit_sequence"):
                tracker.enable_streaming(physics.step)
            if lead:
                summary = measure_lead(physics, tracker, out, settings)
            else:
                summary = measure(physics, tracker, out, settings, handoff=round_trip)
        if lead:
            summary["native_modes"] = native_modes(out)
        if handoff:
            summary = round_trip.report(out, summary)
            summary["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        summary["settings"] = settings
        write_json(out / "trial.json", summary, indent=2)
        print(summary, flush=True)
        return

    import torch
    from motion_models.scripts.masked_inference import MaskedReferencePolicy

    manual = ManualControls(out, settings) if settings.get("mode") == "manual" else None
    if manual:
        manual.check_startup()
    demo = settings.get("demonstration_reference")
    source = ROOT / (demo or settings["checkpoint"])
    if not manual and review_mode(settings).startswith("poster_"):
        source = out / "bootstrap/checkpoint.pt"
    with ExitStack() as stack:
        sim = create_simulator(backend_path, gui=False)
        stack.callback(sim.close)
        physics = G1Simulation(sim, out / "bootstrap/stand", CONTROL_HZ)
        torch.manual_seed(26)
        torch.set_num_threads(1)
        first_skill = "wave_greet" if "handshake_demo" in settings else settings["skills"][0]["skill"]
        if demo:
            from evaluation.scripts.demonstration_reference import DemonstrationReference

            policy = DemonstrationReference(source, physics.names, first_skill, settings["duration_s"])
        elif settings.get("standing_hand_policy"):
            from motion_models.scripts.standing_hands import load_standing_policy
            policy = load_standing_policy(source, physics.names, physics.limits)
        else:
            policy = MaskedReferencePolicy(source, physics.names, physics.limits, first_skill,
                                           model_heading_skills=settings.get("model_heading_skills", ()))
        if "handshake_demo" in settings:
            from evaluation.scripts.handshake_sequence import HandshakeSequence
            policy = HandshakeSequence(policy, physics.names, settings["handshake_demo"])
        if "pelvis_yaw_study" in settings:
            from evaluation.scripts.yaw_trace import YawTrace
            mode = settings["pelvis_yaw_study"]
            pilot = settings.get("pilot", {})
            daily_model = (mode == "model" and pilot.get("pilot_motion") in ("hold", "incoming", "away")
                           and "yield_response" not in pilot)
            if (mode not in ("current", "model") or (pilot.get("route_id") != "pass_left" and not daily_model)
                    or settings["skills"] != [{"time_s": 0.0, "skill": "approach_visitor"}]
                    or settings.get("replan_ticks") != 20 or settings.get("paired_probe") or manual):
                raise ValueError("Expected a supported live approach route at 0.4 s")
            policy.direct_model_yaw = mode == "model"
            policy.yaw_trace = YawTrace(record_poses=settings.get("record_motion_signals", False))
            stack.callback(policy.yaw_trace.close)
        keep_heading = settings.get("keep_cached_heading", False)
        if "keep_cached_heading" in settings and (
            type(keep_heading) is not bool or settings.get("pelvis_yaw_study") != "model"
            or settings.get("resend_cached_window") is not True
        ):
            raise ValueError("Expected a cached-window experiment with direct model yaw")
        tracker = stack.enter_context(open_sim_session(config, out, keep_cached_heading=keep_heading))
        if manual:
            physics.startup_check = manual.check_startup
            write_json(out / "phase.json", {"phase": "initializing"}, atomic=True)
        def advance_held():
            physics.step(hold=True)

        tracker.wait_initialized(advance_held)
        tracker.enter_control(advance_held)
        physics.advance_for(3.5, hold=True)
        physics.wait_for_standing()
        tracker.enable_streaming(physics.step)
        physics.startup_check = None
        if manual:
            write_json(out / "phase.json", {"phase": "warmup"}, atomic=True)
        signals = None
        if settings.get("record_motion_signals") and settings.get("pilot"):
            from evaluation.scripts.motion_signals import MotionSignals
            signals = MotionSignals()
            stack.callback(signals.close)
        summary = run_policy(physics, policy, settings, tracker, out, manual, signals)
        if manual:
            write_json(out / "phase.json", {"phase": "saving"}, atomic=True)
    summary["settings"] = settings
    summary["demonstration_sha256" if demo else "checkpoint_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(out / "trial.json", summary, indent=2)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    try:
        run(args.output, args.config)
    except StartupCancelled:
        write_json(args.output / "phase.json", {"phase": "cancelled"}, atomic=True)
