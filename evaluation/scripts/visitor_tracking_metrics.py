"""Offline bearing alignment and elevated wrist activity for a moving visitor."""
import cv2
import numpy as np


def angular_error(actual, target):
    return np.abs((actual - target + 180) % 360 - 180)


def raised_ranges(times, lateral, height):
    """Peak-to-peak wrist excursion in each centered one-second raised window."""
    ranges = []
    for center in times:
        window = (np.abs(times - center) <= .500001) & (height >= -.10)
        ranges.append(np.ptp(lateral[window]) if window.sum() >= 2 else 0.)
    return np.asarray(ranges)


def activity(times, lateral, height):
    """Fraction of centered one-second windows showing raised lateral motion."""
    return float(np.mean(raised_ranges(times, lateral, height) >= .055))


def tracking(times, frames, xy):
    delta = xy - frames["root_m"][:, :2]
    bearing = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    torso = frames["torso_deg"]
    errors = angular_error(torso, bearing)
    result = dict(mae_deg=float(errors.mean()), p95_deg=float(np.percentile(errors, 95)))
    # Compare a common interior span. Positive offset means the torso trails.
    dt = np.median(np.diff(times))
    n = int(round(.8 / dt))
    if n and len(times) > 2 * n and np.ptp(bearing) > 1e-5:
        offsets = np.arange(-n, n + 1)
        costs = [angular_error(torso[n:-n], bearing[n-k:len(times)-n-k]).mean()
                 for k in offsets]
        result["best_offset_s"] = float(offsets[np.argmin(costs)] * dt)
    for hand in ("left", "right"):
        height = frames["left_wrist_above_shoulder_m" if hand == "left" else "wrist_above_shoulder_m"]
        result[hand + "_activity"] = activity(times, frames[hand + "_wrist_torso_m"][:, 1], height)
    return result


def draw_compass(view, target, torso):
    """Draw headings in a separate top-down compass, forward up and left positive."""
    origin = (95, 350)
    cv2.circle(view, origin, 78, (18, 27, 40), -1)
    for angle, length, color, label, y in (
        (target, 66, (255, 196, 73), "Target", 394),
        (torso, 46, (64, 232, 224), "Torso", 414),
    ):
        rad = np.deg2rad(angle)
        end = (95 - round(length * np.sin(rad)), 350 - round(length * np.cos(rad)))
        cv2.arrowedLine(view, origin, end, color, 3, cv2.LINE_AA, tipLength=.22)
        cv2.putText(view, label, (68, y), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
