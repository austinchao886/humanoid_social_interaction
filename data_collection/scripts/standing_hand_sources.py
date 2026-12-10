"""Prepare named right-arm references from accepted stationary source groups."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from data_collection.scripts.validation.validate_dataset import sha256_file


def prepare(archive, destination):
    archive_hash = sha256_file(archive)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as source:
        manifest = "runtime/welcome-data26/manifest.jsonl"
        rows = [json.loads(line) for line in source.extractfile(manifest)]
        near = [r for r in rows if r["accepted"] and r["near"]]
        if len(near) != 48:
            raise ValueError("Expected all 48 accepted near demonstrations")
        for row in near:
            key = f"near_{row['index']:03d}"
            path = destination / key
            member = row["trial"] + "/episodes/0000.npz"
            if path.exists():
                previous = json.loads((path / "source.json").read_text())
                if (
                    previous["archive_sha256"] != archive_hash
                    or previous["group"] != key
                    or previous["member"] != member
                    or previous["split"] != row["split"]
                    or sha256_file(path / "right_arm.csv") != previous["sha256"]
                ):
                    raise ValueError(f"Existing source differs from the requested demonstration: {path}")
                continue
            blob = source.extractfile(member).read()
            phases = {e["phase"]: e["time_s"] for e in row["welcome_task"]["phases"]}
            with np.load(io.BytesIO(blob), allow_pickle=False) as episode:
                names = episode["joint_names"].tolist()
                indices = [
                    i
                    for i, n in enumerate(names)
                    if n.startswith("right_") and any(j in n for j in ("shoulder", "elbow", "wrist"))
                ]
                if len(indices) != 7 or row["welcome_task"]["walk_required"]:
                    raise ValueError(key)
                times = episode["time_s"]
                keep = (times >= phases["reach"] - 0.04) & (times <= phases["return_to_stand"] + 0.6)
                reference = np.column_stack((times[keep], episode["joint_pos_rad"][keep][:, indices]))
                visitor = episode["visitor_xy_g1_heading_m"][np.searchsorted(times, phases["reach"])].tolist()
            with TemporaryDirectory(dir=destination) as temp:
                stage = Path(temp) / key
                stage.mkdir()
                csv = stage / "right_arm.csv"
                np.savetxt(
                    csv,
                    reference,
                    delimiter=",",
                    header="time_s," + ",".join(names[i] for i in indices),
                    comments="",
                )
                spec = dict(
                    group=key,
                    split=row["split"],
                    archive_sha256=archive_hash,
                    member=member,
                    source_sha256=hashlib.sha256(blob).hexdigest(),
                    visitor_xy=visitor,
                    sha256=sha256_file(csv),
                    offer_source_s=[phases["reach"], phases["hold"] + 0.5],
                    retract_source_s=[phases["lower"], phases["return_to_stand"] + 0.4],
                )
                (stage / "source.json").write_text(json.dumps(spec, indent=2) + "\n")
                stage.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.destination)
