"""Select a scripted evaluation scenario and save the exact inputs for one trial."""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path

import yaml

from evaluation.scripts.poster_visit import POSTER_SCENES, RECEPTION_SCENE, SIDE_SCENES
from common.scripts.config import read_yaml_config
from common.scripts.workspace import WORKSPACE_ROOT as ROOT


CONFIG = ROOT / "evaluation/config/config.yaml"
SCENARIOS = CONFIG.parent / "scenarios"
WAVE_SKILLS = ("wave_greet", "wave_goodbye")
GESTURES = (*WAVE_SKILLS, "beckon")
STANDING_SKILLS = (*GESTURES, "offer_handshake", "retract_hand", "wait_neutral")


def scenario_names():
    return sorted(path.stem for path in SCENARIOS.glob("*.yaml"))


def load_settings(path=CONFIG, scenario=None):
    settings = read_yaml_config(path)
    default = settings.pop("default_scenario", None)
    selected = default if scenario is None else scenario
    if selected is not None:
        names = scenario_names()
        if selected not in names:
            raise ValueError(f"Unknown scenario {selected!r}. Choose one of: {', '.join(names)}")
        preset = read_yaml_config(SCENARIOS / f"{selected}.yaml")
        if set(preset) != {"duration_s", "skills", "visitor"}:
            raise ValueError(f"{selected}: expected duration_s, skills and visitor")
        settings.update(preset, scenario=selected)
    return settings


def validate_timeline(times, duration, label):
    if not times or times[0] != 0 or any(not math.isfinite(t) for t in times):
        raise ValueError(f"{label} must start at zero and use finite times")
    if any(b <= a for a, b in zip(times, times[1:])) or times[-1] > duration:
        raise ValueError(f"{label} must be in increasing order within the trial")


def visitor_position_keyframes(visitor, duration):
    """Return time, world X and world Y for a stationary or translating visitor."""
    position = visitor["position_xy_m"]
    if len(position) != 2 or not all(math.isfinite(value) for value in position):
        raise ValueError("Visitor position must contain finite x and y coordinates")
    frames = visitor.get("position_keyframes_m", [[0, *position]])
    if any(len(row) != 3 or not all(math.isfinite(value) for value in row) for row in frames):
        raise ValueError("Visitor position keyframes require finite time, x and y")
    validate_timeline([row[0] for row in frames], duration, "visitor position keyframes")
    if list(frames[0][1:]) != list(position):
        raise ValueError("Visitor position keyframes must start at position_xy_m")
    return frames


def validate_visitor(visitor, duration):
    visitor_position_keyframes(visitor, duration)
    headings = visitor.get("yaw_keyframes_deg", [])
    validate_timeline([time for time, _ in headings], duration, "yaw keyframes")
    if not all(math.isfinite(angle) for _, angle in headings):
        raise ValueError("Visitor yaw must be finite")


def invite_review_mode(settings):
    side = settings.get("turn_side", settings.get("exhibit_side"))
    if side not in ("left", "right") or not settings.get("record_footfalls"):
        raise ValueError("Invitation review requires a turn side and a footfall recording")
    return "invitation"


DEMONSTRATION_REVIEWS = {"invite_to_exhibit": invite_review_mode}


def review_mode(settings):
    if "planner_approach" in settings:
        return "planner_handoff" if settings.get("planner_handoff") else "planner_approach"
    if settings.get("capture_only"):
        return "capture"
    poster = settings.get("scene") in POSTER_SCENES
    if settings.get("invite_evaluation"):
        return "poster_invitation" if poster else "invitation"
    if settings.get("demonstration_reference"):
        review = DEMONSTRATION_REVIEWS.get(settings["skills"][0]["skill"])
        return review(settings) if review else "demonstration"
    if settings.get("standing_hand_policy"):
        return "poster_standing" if poster else "standing"
    if poster and len(settings["skills"]) == 1 and not settings.get("pilot"):
        return "poster_single"
    return "standard"


def prepare_trial(path, scenario, checkpoint, pilot_route=None, yield_route=None, approach_feedback=False):
    settings = load_settings(path, scenario)
    planner = "planner_approach" in settings
    if planner:
        from evaluation.scripts.planner_approach import validate_settings

        if checkpoint is not None or pilot_route or yield_route or approach_feedback:
            raise ValueError("Planner approach cannot use policy or route overrides")
        validate_settings(settings, handoff=settings.get("planner_handoff") is True)
    if approach_feedback:
        if yield_route not in settings.get("feedback_routes", {}):
            raise ValueError("Choose a configured --yield-route for --approach-feedback")
        profile = settings["feedback_routes"][yield_route]
        settings.update(approach_feedback=profile["mode"], replan_ticks=profile["replan_ticks"])
        if ("paired_start" in settings and
                settings["paired_start"]["replan_ticks"] != profile["replan_ticks"]):
            raise ValueError("Paired start and feedback route require the same replan period")
    if pilot_route or yield_route:
        from data_collection.scripts.approach_route import PILOT_MOTIONS, pilot_settings, yield_settings

        spec = read_yaml_config(ROOT / "data_collection/config/config.yaml")
        if yield_route:
            if yield_route not in spec["yield_routes"]:
                raise ValueError("Unknown yielding scenario")
            route = yield_settings(spec, yield_route)
        else:
            group, motion = pilot_route.split(":")
            if group not in spec["approach_pilot"] or motion not in PILOT_MOTIONS:
                raise ValueError("Unknown pilot family or visitor motion")
            route = pilot_settings(spec, group, motion)
        settings.update(scenario=route["route_id"], pilot=route, duration_s=route["duration_s"],
                        skills=[{"time_s": 0., "skill": "approach_visitor"}],
                        visitor={"position_xy_m": [0.,0.], "yaw_keyframes_deg": [[0.,0.]]})
    duration = settings["duration_s"]
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration_s must be positive")
    skills = settings["skills"]
    # Event-driven skills are validated by the sequence that owns their triggers.
    if "reception" in settings:
        timed = [entry for entry in skills if "time_s" in entry]
    else:
        timed = skills[:-1] if "exhibit_sequence" in settings else skills
    validate_timeline([entry["time_s"] for entry in timed], duration, "skills")
    demo = settings.get("demonstration_reference")
    if settings.get("invite_evaluation") and (
        not settings.get("standing_hand_policy") or demo or settings.get("capture_only")
        or skills != [{"time_s": 0, "skill": "invite_to_exhibit"}]
    ):
        raise ValueError("Invitation scoring requires a checkpoint-driven, single-skill invitation")
    if any(key in settings for key in ("planner_lead", "exhibit_sequence", "reception")):
        from evaluation.scripts.planner_lead import validate_lead

        if checkpoint is not None or pilot_route or yield_route or approach_feedback:
            raise ValueError("Use the lead scenario without route or checkpoint overrides")
        validate_lead(settings)
    elif demo:
        if (len(skills) != 1 or checkpoint is not None or "checkpoint" in settings
                or not (ROOT / demo).is_file()
                or any(settings.get(k) for k in ("standing_hand_policy", "handshake_demo", "paired_probe", "pilot"))):
            raise ValueError("Choose a single-skill demonstration file without a learned policy")
        review_mode(settings)
    elif settings.get("standing_hand_policy"):
        if "handshake_demo" in settings or "paired_probe" in settings:
            raise ValueError("A learned standing trial must use the checkpoint alone")
        allowed = set(STANDING_SKILLS)
        if any(s["skill"] == "present_exhibit" for s in skills):
            if not settings.get("record_footfalls") or not settings.get("capture_only"):
                raise ValueError("Presentation review needs capture_only and record_footfalls")
            allowed.add("present_exhibit")
        if settings.get("invite_evaluation"):
            from evaluation.scripts.invite_semicircle import target_turn_deg

            case = settings["invite_evaluation"]
            expected = target_turn_deg(case["station_deg"], settings.get("turn_side"), case["radius_m"])
            if not math.isclose(case["target_turn_deg"], expected) or not settings.get("record_footfalls"):
                raise ValueError("Invitation trials require the station's target turn and measured footfalls")
            scene = settings["scene"]
            if scene in POSTER_SCENES:
                rear = scene == RECEPTION_SCENE
                station = 0 if rear else 90
                if not rear and scene != SIDE_SCENES.get(settings.get("turn_side")):
                    raise ValueError("Choose the matching side poster or the rear reception scene")
                if case["station_deg"] != station or case["radius_m"] != 3.975:
                    raise ValueError(f"Poster invitation requires station {station} and radius 3.975 m")
            allowed.add("invite_to_exhibit")
        if any(s["skill"] not in allowed for s in skills):
            raise ValueError("Unsupported standing skill")
    elif "handshake_demo" in settings:
        expected = ("wait_neutral", "wave_greet", "offer_handshake", "retract_hand", "wait_neutral")
        if settings.get("capture_only"):
            if any(row["skill"] not in {*expected, "beckon"} for row in skills):
                raise ValueError("Unknown demonstration skill")
        elif tuple(entry["skill"] for entry in skills) != expected:
            raise ValueError("Invalid handshake sequence")
        if any(not math.isclose(entry["time_s"] * 5, round(entry["time_s"] * 5), abs_tol=1e-8)
               for entry in skills):
            raise ValueError("Each handoff must land on a 0.2 s publication boundary")
    elif any(entry["skill"] not in {*GESTURES, "approach_visitor"} for entry in skills):
        raise ValueError("Unknown checkpoint skill in schedule")
    if timed[-1]["time_s"] >= duration:
        raise ValueError("Each skill needs a supported name and time before the end of the trial")
    if not planner:
        validate_visitor(settings["visitor"], duration)

    if checkpoint is not None:
        resolved = (ROOT / checkpoint).resolve(strict=True)
        settings["checkpoint"] = str(resolved.relative_to(ROOT))
    mounted = review_mode(settings).startswith("poster_")
    if mounted:
        relative = Path(settings["checkpoint"])
        if relative.parts[:2] != ("motion_models", "outputs") or ".." in relative.parts:
            raise ValueError("Poster checkpoint must be under motion_models/outputs")
    for key in (("scene",) if demo or planner or mounted else ("checkpoint", "scene")):
        if not (ROOT / settings[key]).is_file():
            raise ValueError(f"Missing {key}: {settings[key]}")

    name = settings.get("scenario")
    if planner:
        name = review_mode(settings)
    elif name not in scenario_names() and not (pilot_route or yield_route):
        name = "scripted"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path("evaluation/outputs") / f"{name}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "scenario.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-mode", action="store_true", help="Print the review mode for the prepared settings")
    parser.add_argument("--list-scenarios", action="store_true", help="List available scenario names")
    parser.add_argument("--scenario", help="Override the default scenario")
    parser.add_argument("--config", type=Path, default=CONFIG, help="Evaluation settings YAML")
    parser.add_argument("--checkpoint", type=Path, help="Use a checkpoint from this workspace")
    parser.add_argument("--approach-feedback", action="store_true",
                        help="Apply the configured live heading or braking feedback for a yielding route")
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--pilot-route", metavar="GROUP:MOTION")
    routes.add_argument("--yield-route", metavar="ROUTE")
    args = parser.parse_args()
    if args.list_scenarios:
        print("\n".join(scenario_names()))
        return
    try:
        if args.review_mode:
            print(review_mode(load_settings(args.config, args.scenario)))
            return
        print(prepare_trial(args.config, args.scenario, args.checkpoint, args.pilot_route, args.yield_route, args.approach_feedback))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
