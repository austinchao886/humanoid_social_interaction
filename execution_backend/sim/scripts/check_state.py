"""Subscribe to the simulated G1 LowState and torso IMU from a separate terminal."""

import argparse
import math
import time
from pathlib import Path

from common.scripts.sonic_python import use_sonic_python
from common.scripts.workspace import WORKSPACE_ROOT as WORKSPACE


def check_state(config_path=None):
    from execution_backend.sim.scripts.connection import configure_sim_dds, load_sim_settings

    backend = load_sim_settings(WORKSPACE, config_path)
    configure_sim_dds(WORKSPACE, backend)
    dds = backend["dds"]

    from cyclonedds.domain import DomainParticipant
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowState_

    participant = DomainParticipant(dds["domain"])
    state_reader = DataReader(
        participant, Topic(participant, dds["lowstate_topic"], LowState_)
    )
    imu_reader = DataReader(
        participant, Topic(participant, dds["secondary_imu_topic"], IMUState_)
    )
    print(
        f"Listening on DDS domain {dds['domain']} ({dds['interface']})...", flush=True
    )

    ticks = []
    imu_count = 0
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        for state in state_reader.take(32):
            if not isinstance(state, LowState_):
                continue
            # The G1 fills the first 29 motor slots in the fixed-size DDS message.
            motors = state.motor_state[:29]
            if len(motors) != 29 or not all(
                math.isfinite(m.q) and math.isfinite(m.dq) for m in motors
            ):
                raise ValueError("LowState contains invalid G1 joint measurements")
            ticks.append(state.tick)

        for imu in imu_reader.take(32):
            if not isinstance(imu, IMUState_):
                continue
            if not math.isclose(math.hypot(*imu.quaternion), 1.0, abs_tol=0.01):
                raise ValueError("Secondary IMU quaternion is not unit length")
            if not all(math.isfinite(rate) for rate in imu.gyroscope):
                raise ValueError("Secondary IMU angular velocity is not finite")
            imu_count += 1

        if len(ticks) >= 10 and ticks[-1] > ticks[0] and imu_count >= 10:
            print(
                f"{dds['lowstate_topic']}: {len(ticks)} samples, tick {ticks[0]} -> {ticks[-1]} ms, 29 body joints"
            )
            print(
                f"{dds['secondary_imu_topic']}: {imu_count} samples, valid quaternion and gyroscope"
            )
            return
        time.sleep(0.005)

    raise TimeoutError(
        f"Expected both live streams; received {len(ticks)} LowState and {imu_count} secondary IMU samples"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Alternative Sim Backend YAML")
    args = parser.parse_args()
    use_sonic_python("execution_backend.sim.scripts.check_state")
    try:
        check_state(args.config)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
