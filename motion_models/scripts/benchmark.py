"""Launch one isolated MuJoCo benchmark with native SONIC and read-only source mounts."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "motion_models"
LEGACY = ROOT.parent / "socialnav_humanoid_ws"
BASELINE = LEGACY / "motion_pipeline/motion_pipeline/evaluation/runs/mlp-visitors-20261127a/startup-diagnostic/100/initial-pose.pt"


def launch(args):
    if args.policy == "legacy" and args.checkpoint:
        raise ValueError("The MLP100 benchmark always uses its pinned checkpoint")
    if args.policy != "legacy" and args.checkpoint is None:
        folder = "masked_wave_beckon_v1" if args.policy == "candidate" else "wave_beckon_20261204T221049802445Z"
        args.checkpoint = MODULE / "outputs" / folder / "checkpoint.pt"
    if args.checkpoint and not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    name = "masked-g1-" + stamp.lower()
    output = MODULE / "outputs" / "masked_benchmark" / (args.policy + "-" + args.case + "-" + stamp)
    output.mkdir(parents=True)
    image = subprocess.check_output(["docker", "inspect", "sonic_tracker", "--format", "{{.Image}}"], text=True).strip()
    passwd = output / "passwd"
    passwd.write_text(f"root:x:0:0:root:/root:/bin/sh\nrunner:x:{os.getuid()}:{os.getgid()}:Simulation:/tmp:/bin/sh\n")
    mounts = {
        "/etc/passwd": passwd,
        "/new": ROOT,
        "/workspace": LEGACY / "motion_pipeline",
        "/workspace/vendor/GR00T-WholeBodyControl": ROOT / "third_party/GR00T-WholeBodyControl",
        "/sonic": ROOT / "third_party/GR00T-WholeBodyControl",
        "/motion_exchange": LEGACY / "motion_exchange",
        "/motion_generation_model": LEGACY / "motion_models/motion_generation_model",
        "/motion_eval_assets/checkpoint.pt": BASELINE,
        "/motion_eval_run": output,
    }
    paths = ["/new", "/motion_generation_model/src", "/workspace/tools/analysis/visitor_flow",
             "/workspace/tools/analysis", "/workspace/packages/motion_contracts", "/workspace",
             "/sonic", "/sonic/external_dependencies/unitree_sdk2_python"]
    env = {
        "PYTHONPATH": ":".join(paths), "PYTHONDONTWRITEBYTECODE": "1",
        "SONIC_DDS_DOMAIN": "73", "DDS_DOMAIN": "73", "DDS_INTERFACE": "lo", "SONIC_INTERFACE": "lo",
        "SONIC_LOWSTATE_TOPIC": "rt/lowstate", "SONIC_LOWCMD_TOPIC": "rt/lowcmd",
        "SONIC_SECONDARY_IMU_TOPIC": "rt/secondary_imu", "CYCLONEDDS_URI": "file:///new/execution_backend/sim/cyclonedds.xml",
        "SONIC_SIM_SYNC_REFERENCE_TO_LOWSTATE_TICK": "1", "SONIC_SIM_TICK_DELTA_PER_CONTROL": "20",
        "SONIC_SIM_COMMAND_PUBLISH_HZ": "50", "SONIC_NATIVE_MODE": "unsupported_contact_gate",
        "SONIC_SIM_HISTORY_WARMUP_TICKS": "10", "LD_LIBRARY_PATH": "/opt/onnxruntime/lib:/lib/x86_64-linux-gnu",
        "VISITOR_MJ_POSE_HOLD": "1", "MOTION_EVAL_RUN": name, "MUJOCO_GL": "egl",
        "HOME": "/tmp", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NVIDIA_DRIVER_CAPABILITIES": "all",
    }
    command = ["docker", "run", "--rm", "--pull=never", "--name", name, "--network", "none",
               "--tmpfs", "/tmp:rw,mode=1777,exec", "--cpus", "5", "--gpus", "device=1", "--user", f"{os.getuid()}:{os.getgid()}", "-w", "/workspace"]
    for target, source in mounts.items():
        flags = "" if target == "/motion_eval_run" else ",readonly"
        command.extend(["--mount", f"type=bind,src={source},dst={target}{flags}"])
    for key, value in env.items():
        command.extend(["-e", f"{key}={value}"])
    command.extend(["--entrypoint", "/opt/sonic-teleop/bin/python", image, "-u", "-m",
                    "motion_models.scripts.benchmark_worker", args.policy, args.case])
    if args.checkpoint:
        checkpoint = Path(args.checkpoint).resolve()
        command.extend(["--checkpoint", str(Path("/new") / checkpoint.relative_to(MODULE.parent))])
    print(output, flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["legacy", "main", "candidate"])
    parser.add_argument("case", choices=["combined", "front", "turn_in_place", "wave_left", "wave_right", "beckon_left", "beckon_right", "wide", "wide_clearance"])
    parser.add_argument("--checkpoint", type=Path)
    launch(parser.parse_args())
