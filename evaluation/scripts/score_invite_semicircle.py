"""Review every semicircle capture and keep failed attempts visible."""
import argparse
import json
import math
from pathlib import Path

from common.scripts.workspace import WORKSPACE_ROOT as ROOT
from common.scripts.json_files import write_json


def failures(case, metrics):
    side = case["side"]
    expected = case["target_turn_deg"] * (1 if side == "left" else -1)
    primary = metrics["final_arms"][side]
    secondary = metrics["final_arms"][metrics["pivot"]]
    checks = {
        "torso": abs(metrics["turn_deg"] - expected) <= 5,
        "pointing": primary["forearm_to_exhibit_deg"] <= 15,
        "extended_arm": primary["elbow_open_deg"] >= 150,
        "bent_arm": secondary["elbow_open_deg"] <= 120 and secondary["forearm_to_exhibit_deg"] <= 45,
        "rear_step": metrics["rear_step_cm"] >= 5 and len(metrics["rear_airborne_intervals_s"]) == 1,
        "pivot": metrics["pivot_support_fraction"] >= .98 and metrics["pivot_max_travel_cm"] <= 8,
        "hold": metrics["hold_both_feet_supported"] and metrics["final_half_second_torso_range_deg"] <= 2,
        "upright": metrics["min_pelvis_height_m"] >= .65,
        "visitor": metrics["visitor_contact_ticks"] == 0,
        "complete": metrics["physics_samples"] == 1400,
    }
    return [name for name, passed in checks.items() if not passed]


def audit(outputs, recipe):
    expected = {case["id"]: case for case in recipe["cases"]}
    if len(expected) != len(recipe["cases"]):
        raise ValueError("Duplicate case IDs")
    rows = []
    for path in sorted(outputs.glob("scripted_*/invite_metrics.json")):
        trial = json.loads((path.parent / "trial.json").read_text())
        case = trial["settings"].get("invite_case")
        if not case or case["id"] not in expected:
            continue
        spec = expected[case["id"]]
        target = 90 - spec["angle_deg"] / 2
        phi = math.radians(spec["angle_deg"] * (1 if spec["side"] == "right" else -1))
        radius = recipe["radius_m"]
        start = (radius * math.cos(phi), radius * math.sin(phi))
        if (any(case[k] != spec[k] for k in ("side", "angle_deg", "source"))
                or case["radius_m"] != radius or case["target_turn_deg"] != target
                or case["exhibit_xy_m"] != [0., 0.] or math.dist(case["nominal_g1_xy_m"], start) > 1e-7):
            raise ValueError(f"Case geometry or source mismatch in {path.parent.name}")
        metrics = json.loads(path.read_text())
        reasons = failures(case, metrics)
        rows.append(dict(trial=path.parent.name, case=case, reference_sha256=trial["demonstration_sha256"],
                         metrics=metrics, failures=reasons))
    return dict(expected_ids=list(expected), trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "evaluation/outputs")
    parser.add_argument("--recipe", type=Path, default=ROOT / "evaluation/experiments/invite_semicircle_v1/recipe.json")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.outputs, json.loads(args.recipe.read_text()))
    write_json(args.report, result, indent=2)
    for row in result["trials"]:
        m = row["metrics"]
        print(row["case"]["id"], round(m["turn_deg"], 1),
              round(m["final_arms"][row["case"]["side"]]["forearm_to_exhibit_deg"], 1),
              ",".join(row["failures"]) or "passed")
