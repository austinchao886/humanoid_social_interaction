"""Local web console for the workspace's isolated MuJoCo evaluation runner."""
import argparse
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit

import yaml

from motion_models.scripts.checkpoints import checkpoint_revision
from evaluation.scripts.scenarios import load_settings
from execution_backend.sim.scripts.runtime import load_sonic_profile
from common.scripts.config import read_yaml_config
from common.scripts.json_files import read_json, write_json
from common.scripts.workspace import WORKSPACE_ROOT as ROOT

OUTPUTS = ROOT / "evaluation/outputs"
STATIC = ROOT / "evaluation/web"
GESTURES = ("wave_greet", "beckon")
STANDING_SKILLS = (*GESTURES, "offer_handshake", "retract_hand", "wait_neutral")
FILES = {"wave_beckon.mp4", "wrist_tracks.csv", "wrist_tracks.png", "wrist_scores.json", "executed_trajectory.npz",
         "handshake_sequence.mp4", "handshake_scores.json"}
RUN_ID = re.compile(r"manual_[0-9a-f]{16}")


def read(path, default=None):
    return read_json(path) if path.is_file() else default


class Console:
    def __init__(self):
        OUTPUTS.mkdir(exist_ok=True)
        self.instance = (OUTPUTS / ".console.lock").open("a")
        fcntl.flock(self.instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock = threading.RLock()
        self.current = None
        self.process = None
        self.monitor = None
        self.checkpoint_stamp = None
        self.choices = []
        self.defaults = load_settings()

    def close(self):
        """Finish saving the current trial before releasing the console lock."""
        with self.lock:
            if self.current and self.process.poll() is None:
                (self.folder(self.current) / "stop.request").touch()
            monitor = self.monitor
        if monitor is not None:
            monitor.join()
        self.instance.close()

    def checkpoints(self):
        scene = self.defaults["scene"]
        stamp = (scene, checkpoint_revision(ROOT))
        with self.lock:
            if stamp != self.checkpoint_stamp:
                runtime = load_sonic_profile(ROOT)
                cwd = runtime["workdir"]
                vendor_dir = "third_party/GR00T-WholeBodyControl"
                vendor = ROOT / vendor_dir
                if os.environ.get("APPROACH_VENDOR"):
                    vendor = Path(os.environ["APPROACH_VENDOR"]).resolve()
                elif not (vendor / "gear_sonic").is_dir():
                    main = os.environ.get("HUMANOID_MAIN_CHECKOUT") or Path.home() / "Documents/humanoid_motion_ws"
                    vendor = Path(main) / vendor_dir
                command = ["docker", "run", "--rm", "--pull=never", "--network=none",
                           "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp",
                           "-e", f"PYTHONPATH={cwd}/{vendor_dir}:{cwd}/{vendor_dir}/external_dependencies/unitree_sdk2_python",
                           "-v", f"{ROOT}:{cwd}:ro", "-v", f"{vendor}:{cwd}/{vendor_dir}:ro",
                           "-w", cwd, "--entrypoint", runtime["virtual_env"] + "/bin/python", runtime["image_id"],
                           "-m", "motion_models.scripts.checkpoints", "--scene", scene]
                choices = {}
                for skills in (GESTURES, STANDING_SKILLS):
                    result = subprocess.run([*command, *skills], capture_output=True, text=True, timeout=90, check=True)
                    for path in json.loads(result.stdout):
                        choices[path] = {"path": path, "compatible": True, "skills": skills}
                self.choices = [choices[path] for path in sorted(choices)]
                self.checkpoint_stamp = stamp
            return self.choices

    def folder(self, name):
        if not isinstance(name, str) or not RUN_ID.fullmatch(name):
            raise ValueError("Invalid trial id")
        path = OUTPUTS / name
        if not path.is_dir():
            raise ValueError("Unknown trial")
        return path

    def start(self, checkpoint):
        choice = next((c for c in self.checkpoints() if c["path"] == checkpoint and c["compatible"]), None)
        if choice is None:
            raise ValueError("Select a compatible masked checkpoint from the list")
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError("請先結束目前的試跑")
            name = "manual_" + secrets.token_hex(8)
            folder = OUTPUTS / name
            folder.mkdir()
            standing = "wait_neutral" in choice["skills"]
            initial = "wait_neutral" if standing else "wave_greet"
            settings = dict(self.defaults, mode="manual", checkpoint=checkpoint, standing_hand_policy=standing,
                            skills=[dict(time_s=0, skill=initial)])
            settings.pop("scenario", None)
            (folder / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
            command = dict(skill=initial, pose_revision=0, keys=[], keys_until=0)
            write_json(folder / "control.json", command, atomic=True)
            with (folder / "console.log").open("w") as log:
                self.process = subprocess.Popen(["bash", "evaluation/run_files/evaluate.sh", "--manual-run", name],
                                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            self.current = name
            self.monitor = threading.Thread(target=self.finish, args=(folder, self.process))
            self.monitor.start()
            return {"id": name}

    def finish(self, folder, process):
        code = process.wait()
        phase = read(folder / "phase.json", {}).get("phase")
        status = "failed" if code else ("cancelled" if phase == "cancelled" else "completed")
        result = {"phase": status}
        if code:
            lines = (folder / "console.log").read_text(errors="replace").splitlines()
            result["detail"] = next((x for x in reversed(lines) if x.strip()), f"Worker exited {code}")
        with self.lock:
            write_json(folder / "result.json", result, atomic=True)
            if self.process is process:
                self.current = None

    def state(self, name):
        if not name:
            return {"phase": "idle"}
        folder = self.folder(name)
        result = read(folder / "result.json", {})
        live = read(folder / "live.json", {})
        phase = read(folder / "phase.json", {}).get("phase", "starting")
        if live and phase != "saving":
            phase = "running"
        if (folder / "stop.request").exists() and not result:
            phase = "stopping"
        phase = result.get("phase", phase)
        if name != self.current and not result and phase != "cancelled":
            phase = "interrupted"
        settings = read_yaml_config(folder / "settings.yaml")
        return {"id": name, "phase": phase, "detail": result.get("detail"),
                "checkpoint": settings["checkpoint"],
                "skills": STANDING_SKILLS if settings.get("standing_hand_policy") else GESTURES,
                "live": {k: v for k, v in live.items() if k != "qpos"},
                "frame": (folder / "frame.jpg").exists(),
                "files": sorted(p for p in FILES if (folder / p).is_file() and phase == "completed")}

    def control(self, name, action, body):
        with self.lock:
            folder = self.folder(name)
            if name != self.current or not self.process or self.process.poll() is not None:
                raise ValueError("這場試跑已經結束")
            if action == "stop":
                (folder / "stop.request").touch()
                return {}
            session = self.state(name)
            if session["phase"] != "running":
                raise ValueError("等待模擬進入可操作狀態")
            command = read(folder / "control.json")
            if action == "skill":
                if body.get("skill") not in session["skills"]:
                    raise ValueError("這個 checkpoint 不支援所選的技能")
                command["skill"] = body["skill"]
            elif action == "keys" and isinstance(body.get("keys"), list) and all(k in list("wasdqe") for k in body["keys"]):
                command.update(keys=body["keys"], keys_until=time.monotonic() + .35)
            elif action == "pose" and isinstance(body.get("pose"), list) and len(body["pose"]) == 3:
                pose = body["pose"]
                if not all(type(x) in (int, float) and math.isfinite(x) for x in pose):
                    raise ValueError("請輸入有限的 x、y 與朝向角度")
                command.update(pose=pose, pose_revision=command["pose_revision"] + 1, keys=[], keys_until=0)
            else:
                raise ValueError("Unknown control")
            write_json(folder / "control.json", command, atomic=True)
            return {}


class Handler(BaseHTTPRequestHandler):
    def respond(self, data, status=200, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def document(self, data, status=200):
        self.respond(json.dumps(data, ensure_ascii=False).encode(), status)

    def file(self, path):
        if not path.is_file():
            return self.document({"error": "File unavailable"}, 404)
        with path.open("rb") as handle:
            size = handle.seek(0, 2)
            start, end = 0, size - 1
            request = self.headers.get("Range")
            if request:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", request)
                if not match:
                    return self.send_error(416)
                start = int(match[1])
                end = min(int(match[2]), end) if match[2] else end
                if start > end:
                    return self.send_error(416)
            self.send_response(206 if request else 200)
            if request:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                block = handle.read(min(65536, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def local_request(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return urlsplit("//" + host).hostname in {"localhost", "127.0.0.1"} and (
            not origin or urlsplit(origin).netloc == host)

    def do_GET(self):
        console = self.server.console
        try:
            if not self.local_request():
                return self.send_error(403)
            url = urlsplit(self.path)
            args = parse_qs(url.query)
            name = args.get("id", [None])[0]
            if url.path in {"/", "/app.js", "/style.css"}:
                return self.file(STATIC / (url.path.lstrip("/") or "index.html"))
            if url.path == "/api/setup":
                history = sorted(OUTPUTS.glob("manual_*/settings.yaml"), key=lambda p: p.stat().st_mtime, reverse=True)
                return self.document(dict(checkpoints=console.checkpoints(), default=console.defaults["checkpoint"],
                                          current=console.current,
                                          history=[{"id": p.parent.name, "started": p.stat().st_mtime,
                                                    "checkpoint": Path(read_yaml_config(p)["checkpoint"]).parent.name}
                                                   for p in history]))
            if url.path == "/api/state":
                return self.document({**console.state(name), "current": console.current})
            if url.path == "/api/frame":
                return self.file(console.folder(name) / "frame.jpg")
            if url.path == "/api/file" and args.get("name", [""])[0] in FILES:
                return self.file(console.folder(name) / args["name"][0])
            return self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            self.document({"error": str(exc)}, 400)

    def do_POST(self):
        try:
            if not self.local_request() or self.headers.get_content_type() != "application/json":
                return self.send_error(403)
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 8192:
                return self.send_error(400)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                return self.send_error(400)
            if self.path == "/api/start":
                value = self.server.console.start(data.get("checkpoint"))
            elif self.path in {"/api/skill", "/api/pose", "/api/keys", "/api/stop"}:
                value = self.server.console.control(data.get("id"), self.path.split("/")[-1], data)
            else:
                return self.send_error(404)
            self.document(value)
        except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
            self.document({"error": str(exc)}, 400)

    def log_message(self, fmt, *args):
        if not args or not str(args[0]).startswith(("GET /api/state", "GET /api/frame", "POST /api/keys")):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as http:
        console = Console()
        http.console = console
        print(f"G1 Evaluation ready at http://127.0.0.1:{args.port}", flush=True)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            console.close()


if __name__ == "__main__":
    main()
