"""List episodes or replay the trajectory selected in replay.sh."""

import argparse
import json
import os
import sys

from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT

PROCESSED = DATA_COLLECTION_ROOT / "data/processed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", help="Collection path under data/processed")
    parser.add_argument("default_episode", help="Episode ID selected in replay.sh")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--list", action="store_true", help="Show episode IDs and exit")
    selection.add_argument("--episode", help="Choose an episode ID for this run")
    parser.add_argument("--source", choices=("measured", "reference"), help="Trajectory to use for paired data")
    args = parser.parse_args()

    try:
        if not args.collection.strip():
            raise ValueError("Set collection to its path under data/processed")
        collection = (PROCESSED / args.collection).resolve()
        collection.relative_to(PROCESSED.resolve())
        with (collection / "manifest.jsonl").open(encoding="utf-8") as manifest:
            episode_ids = [json.loads(line)["episode_id"] for line in manifest if line.strip()]

        if args.list:
            for episode_id in episode_ids:
                print(episode_id)
            return

        episode_id = args.episode if args.episode is not None else args.default_episode
        if episode_id not in episode_ids:
            raise ValueError(f"Episode {episode_id!r} is absent from {args.collection}. Use --list to see its IDs.")

        command = [sys.executable, "-m", "data_collection.scripts.replay", str(collection), episode_id]
        if args.source is not None:
            command.extend(["--source", args.source])
        os.execv(sys.executable, command)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Replay selection failed: {error}\n")


if __name__ == "__main__":
    main()
