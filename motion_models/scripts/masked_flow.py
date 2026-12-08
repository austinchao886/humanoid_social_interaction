"""The shared training/runtime observation contract for G1 Flow policies."""
import numpy as np

HISTORY = np.arange(-24, 1, 4)
KNOTS = np.arange(5, 61, 5)
# Order is the numeric skill ID encoded in slot 77 of existing checkpoints.
LABELS = {
    "wave_greet": "attract_attention_wave_right_hand",
    "beckon": "beckon_come_closer_both_hands",
    "approach_visitor": "approach_visitor",
}
GROUPS = {"robot_state", "visitor_bearing", "visitor_relative_xy",
          "visitor_velocity_xy", "current_skill", "gesture_timing"}


def observation_masks(definitions, version):
    """Validate once at the config/checkpoint boundary and canonicalize group order."""
    if version not in (1, 2) or not isinstance(definitions, dict) or not definitions:
        raise ValueError("Invalid observation mask version or missing skill definitions")
    masks = {}
    for skill, groups in definitions.items():
        if skill not in LABELS or not isinstance(groups, list) or not groups:
            raise ValueError(f"Invalid observation mask for {skill}")
        if version == 1:
            if skill not in ("wave_greet", "beckon") or groups != ["visitor_bearing"]:
                raise ValueError(f"Unsupported v1 observation mask for {skill}")
            groups = ["robot_state", "visitor_bearing", "current_skill", "gesture_timing"]
        if any(not isinstance(group, str) or group not in GROUPS for group in groups):
            raise ValueError(f"Unknown observation group for {skill}: {groups}")
        if len(set(groups)) != len(groups) or {"visitor_bearing", "visitor_relative_xy"} <= set(groups):
            raise ValueError(f"Duplicate or conflicting observation groups for {skill}: {groups}")
        masks[skill] = sorted(groups)
    return masks


def measured_xy_velocity(current, previous, dt):
    """Backward difference in world XY; the first observation has no measured motion."""
    if previous is None:
        return np.zeros_like(current, dtype=float)
    dt = np.asarray(dt)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Visitor timestamps must be finite and increasing")
    return (current - previous) / dt[..., None]


def pelvis_angles(quaternion):
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.stack((np.arctan2(2 * (w*x+y*z), 1 - 2 * (x*x+y*y)),
                     np.arcsin(np.clip(2 * (w*y-x*z), -1, 1)),
                     np.arctan2(2 * (w*z+x*y), 1 - 2 * (y*y+z*z))), axis=-1)


def wave_rhythm(seconds):
    phase = 2 * np.pi * (np.asarray(seconds) - 4.6) * (1. / 3.45)
    return np.stack((np.sin(phase), np.cos(phase)), axis=-1).astype(np.float32)


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def masked_frames(joints, speeds, root, root_velocity, visitor_xy, seconds, conditioning,
                  mean, mask, *, visitor_velocity_xy=None):
    """Encode one frame or a batch. Unselected slots equal the normalization mean."""
    values = np.broadcast_to(mean, joints.shape[:-1] + (86,)).astype(np.float32, copy=True)
    angles = pelvis_angles(root[..., 3:7])
    cosine = np.cos(angles[..., 2])
    sine = np.sin(angles[..., 2])

    def local(xy):
        x, y = xy[..., 0], xy[..., 1]
        return np.stack([cosine * x + sine * y, -sine * x + cosine * y], axis=-1)

    if "robot_state" in mask:
        values[..., :67] = np.concatenate(
            [joints, speeds, angles[..., :2], root[..., 2:3],
             local(root_velocity[..., :2]), root_velocity[..., 2:]], axis=-1)
    relative = local(visitor_xy - root[..., :2])
    if "visitor_bearing" in mask:
        radius = np.linalg.norm(relative, axis=-1, keepdims=True)
        if np.any(radius < 1e-6):
            raise ValueError("Visitor bearing is undefined at the robot origin")
        values[..., 67:69] = 2.0 * relative / radius
    elif "visitor_relative_xy" in mask:
        values[..., 67:69] = relative
    if "visitor_velocity_xy" in mask:
        if visitor_velocity_xy is None:
            raise ValueError("Velocity mask needs a measured visitor XY velocity")
        values[..., 71:73] = local(visitor_velocity_xy)
    if "current_skill" in mask:
        values[..., 77] = conditioning[..., 0]
    if "gesture_timing" in mask:
        # Preserve the legacy gesture clocks and their constant marker slots.
        values[..., 73] = 1
        values[..., 74:76] = wave_rhythm(seconds)
        values[..., 76] = 1
        values[..., 78:86] = conditioning[..., 1:]
    if not np.isfinite(values).all():
        raise ValueError("Invalid masked observation")
    return values


def episode_observations(joints, speeds, root, root_velocity, visitor_xy, times,
                         conditioning, mean, masks):
    """Produce training frames and the earliest valid history index at each tick."""
    n = len(times)
    if not n:
        raise ValueError("An observation episode must contain at least one frame")
    velocities = np.zeros_like(visitor_xy, dtype=float)
    velocities[1:] = measured_xy_velocity(visitor_xy[1:], visitor_xy[:-1], np.diff(times))
    skills = np.asarray(list(LABELS))[conditioning[:, 0].astype(int)]
    boundaries = np.r_[0, np.flatnonzero(skills[1:] != skills[:-1]) + 1, n]
    features = np.empty((n, 86), dtype=np.float32)
    history_start = np.empty(n, dtype=int)
    first_history_frame = 0
    previous_mask = None
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        skill = skills[start]
        if skill not in masks:
            raise ValueError(f"Episode contains {skill} without a training mask")
        mask = masks[skill]
        if mask != previous_mask:
            first_history_frame = start
        rows = slice(start, stop)
        history_start[rows] = first_history_frame
        features[rows] = masked_frames(joints[rows], speeds[rows], root[rows], root_velocity[rows],
                                       visitor_xy[rows], times[rows], conditioning[rows], mean, mask,
                                       visitor_velocity_xy=velocities[rows])
        previous_mask = mask
    return features, history_start


def schedule_for(segments):
    return [{"time_s": segment["start_s"], "intent": LABELS[segment["skill_id"]]} for segment in segments]



def conditioning_at(times, schedule):
    """Phase and transition clock used by the source demonstrations (50 Hz)."""
    times = np.asarray(times)
    starts = np.array([row["time_s"] for row in schedule])
    ids = np.array([list(LABELS.values()).index(row["intent"]) for row in schedule])
    current = np.maximum(0, np.searchsorted(starts, times, side="right") - 1)
    previous = np.maximum(0, current - 1)
    origins = starts.astype(float).copy()
    origins[0] = 4.6
    period = np.array([13.8 / 16, 1.5, np.inf])  # Approach has no gesture phase.
    def phase(index):
        return 2 * np.pi * np.maximum(0, times - origins[index]) / period[ids[index]]
    def smooth(value):
        value = np.clip(value, 0, 1)
        return value**3 * (value * (6 * value - 15) + 10)
    now = phase(current)
    old = phase(previous)
    weight = np.where(current == 0, 1., smooth((times - starts[current]) / 0.92))
    envelope = smooth((times - 3.42) / (4.6 - 3.42))
    return np.stack([ids[current], ids[previous], np.sin(now), np.cos(now),
                     np.sin(old), np.cos(old), weight, envelope, np.zeros_like(times)], axis=-1).astype(np.float32)
