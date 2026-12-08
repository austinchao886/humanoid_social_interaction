"""Read native catch-up events and check the quaternion used to reset heading."""

import csv
import re

import numpy as np


def quat_yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def log_quat(text, prefix):
    item = re.search(re.escape(prefix) + r"([^\n]+)", text)
    if item is None:
        raise ValueError(f"Missing logged quaternion: {prefix}")
    value = np.fromstring(item.group(1), sep=",")
    if len(value) != 4 or not np.isclose(np.linalg.norm(value), 1, atol=2e-5):
        raise ValueError("Invalid native reset quaternion")
    return value / np.linalg.norm(value)


def reset_events(folder):
    log = (folder / "sonic.log").read_text(errors="replace")
    headers = list(
        re.finditer(
            r"\[StreamedMotionMerger\] Processing (\d+) frames, incoming_frame_start=(\d+), frame_step=1",
            log,
        )
    )
    with np.load(folder / "yaw_trace.npz") as saved:
        first = saved["first_tick"]
        tick = saved["publish_tick"]
        counts = saved["length"]
        ends = np.cumsum(counts)
        quats = saved["published_quat"]
        native_indices = set(saved["native_index"].tolist())
        offset = 175  # policy warmup frames on the same 50 Hz stream
        by_frame = {int(frame) + offset: i for i, frame in enumerate(first)}
    with (folder / "controller/motion_name.csv").open() as stream:
        modes = {int(r["index"]): r["motion_name"] for r in csv.DictReader(stream)}
    assert all(modes.get(i) == "streamed" for i in native_indices)
    result = []
    seen = set()
    for j, m in enumerate(headers):
        frame = int(m.group(2))
        if frame not in by_frame:
            continue
        i = by_frame[frame]
        assert i not in seen
        seen.add(i)
        text = log[m.end() : headers[j + 1].start() if j + 1 < len(headers) else len(log)]
        if "forcing catch-up" not in text:
            continue
        same = re.search(r"incoming_frame_end \((\d+)\) <= stream_window_end \((\d+)\)", text)
        assert same and same.group(1) == same.group(2) and "did_catchup=1" in text
        assert "Reset delta heading to 0" in text
        robot = log_quat(text, "Reset heading state to ")
        ref = log_quat(text, "Reset init reference data root rotation to current frame: ")
        window = quats[ends[i] - counts[i] : ends[i]].astype(float)
        window /= np.linalg.norm(window, axis=1, keepdims=True)
        distances = np.degrees(2 * np.arccos(np.clip(np.abs(window @ ref), 0.0, 1.0)))
        frame_offset = int(np.argmin(distances))
        diff = distances[frame_offset]
        if diff > 0.002 or frame_offset > 1:
            raise ValueError(
                "Native heading reset does not match the opening of the transmitted window"
            )
        delta = quat_yaw(robot) - quat_yaw(ref)
        result.append(
            (
                tick[i] / 50.0,
                int(same.group(1)),
                np.degrees(quat_yaw(robot)),
                np.degrees(quat_yaw(ref)),
                np.degrees(np.angle(np.exp(1j * delta))),
                frame_offset,
                diff,
            )
        )
    assert len(seen) == len(tick)
    events = np.asarray(result)
    np.testing.assert_allclose(events[:, 0], np.arange(0.2, 16.5, 0.4), atol=1e-7)
    return events
