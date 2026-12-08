"""Record an approach demonstration that runs a learner checkpoint or records its observations.

Data Collection owns the capture; Evaluation supplies the Motion Models pieces.
"""

import argparse
from pathlib import Path

from data_collection.scripts.collect_approach import collect
from evaluation.scripts.native_observation_stream import NativeObservationStream
from evaluation.scripts.takeover_learner import TakeoverLearner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.out, start_learner=TakeoverLearner.start, observation_stream=NativeObservationStream)


if __name__ == "__main__":
    main()
