"""The shared training/runtime observation contract for the two-skill Flow policy."""
import numpy as np

HISTORY = np.arange(-24, 1, 4)
KNOTS = np.arange(5, 61, 5)
LABELS = {"wave_greet": "attract_attention_wave_right_hand", "beckon": "beckon_come_closer_both_hands"}
MASKS = {skill: ["visitor_bearing"] for skill in LABELS}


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


def masked_frames(joints, speeds, root, root_velocity, visitor_xy, seconds, conditioning, mean, mask):
    """86 features in the MLP100 order. Hidden channels are zero after normalization."""
    if mask != ["visitor_bearing"]:
        raise ValueError(f"Unsupported environmental observation mask: {mask}")
    angles = pelvis_angles(root[..., 3:7])
    cosine = np.cos(angles[..., 2])
    sine = np.sin(angles[..., 2])

    def local(xy):
        x, y = xy[..., 0], xy[..., 1]
        return np.stack([cosine * x + sine * y, -sine * x + cosine * y], axis=-1)

    relative = local(visitor_xy - root[..., :2])
    radius = np.linalg.norm(relative, axis=-1, keepdims=True)
    if np.any(radius < 1e-6):
        raise ValueError("Visitor bearing is undefined at the robot origin")
    # Fixed two-metre feature scale matches the pretrained network's positional units.
    direction = 2.0 * relative / radius
    hidden = np.broadcast_to(mean[69:73], joints.shape[:-1] + (4,))
    one = np.ones_like(joints[..., :1])
    values = np.concatenate([joints, speeds, angles[..., :2], root[..., 2:3],
                             local(root_velocity[..., :2]), root_velocity[..., 2:], direction,
                             hidden, one, wave_rhythm(seconds), one, conditioning], axis=-1)
    if values.shape[-1] != 86 or not np.isfinite(values).all():
        raise ValueError("Invalid masked observation")
    return values.astype(np.float32)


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
    period = np.array([13.8 / 16, 1.5])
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
