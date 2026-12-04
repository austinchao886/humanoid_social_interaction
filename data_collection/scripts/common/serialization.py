"""JSON and NumPy-compatible serialization shared by conversion tools."""

import json
import math
import struct


def write_json(file_path, d):
    file_path.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def pack_npy(dtype, shape, values):
    values = list(values)
    if len(values) != math.prod(shape):
        raise ValueError("output array size mismatch")
    if dtype == "unicode":
        width = max(1, max(map(len, values), default=1))
        descr = "<U" + str(width)
        raw = b"".join(s.ljust(width, "\0").encode("utf-32-le") for s in values)
    else:
        descr = {"float32": "<f4", "float64": "<f8", "bool": "|b1"}[dtype]
        raw = struct.pack(
            "<" + {"float32": "f", "float64": "d", "bool": "?"}[dtype] * len(values),
            *values,
        )
    header = repr(
        {"descr": descr, "fortran_order": False, "shape": tuple(shape)}
    ).encode()
    header += b" " * ((-(10 + len(header) + 1)) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + raw
