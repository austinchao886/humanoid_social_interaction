"""Read and write JSON files with the workspace's finite-number rule."""

import json
from pathlib import Path


def _reject_nonfinite(value):
    raise ValueError("nonfinite JSON")


def read_json(path, *, reject_nonfinite=False):
    """Return the JSON value in a file. With reject_nonfinite, NaN and Infinity raise ValueError."""
    text = Path(path).read_text()
    if reject_nonfinite:
        return json.loads(text, parse_constant=_reject_nonfinite)
    return json.loads(text)


def write_json(path, value, *, indent=None, atomic=False):
    """Write a value as JSON. NaN and Infinity are refused.

    With atomic, the file is written beside the target and renamed over it, so a
    reader sees either the previous or the new complete revision.
    """
    path = Path(path)
    text = json.dumps(value, indent=indent, allow_nan=False)
    if indent is not None:
        text += "\n"
    if not atomic:
        path.write_text(text, encoding="utf-8")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
