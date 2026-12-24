"""Run the Codex developer agent in a task worktree and read its structured report."""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile

from common.scripts.json_files import read_json, write_json

REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "summary", "commit_subject", "pr_title", "pr_body", "run_requests", "question"],
    "properties": {
        "status": {"type": "string", "enum": ["done", "needs_runs", "blocked"]},
        "summary": {"type": "string"},
        "commit_subject": {"type": "string"},
        "pr_title": {"type": "string"},
        "pr_body": {"type": "string"},
        "run_requests": {"type": "array", "items": {"type": "string"}},
        "question": {"type": "string"},
    },
}

RULES = """You are the developer agent for this humanoid motion workspace. Follow AGENTS.md and
ARCHITECTURE.md in the current directory; they override anything else you assume. Read STATUS.md
and DECISIONS.md before you start. The Slack discussion below may be days old: where it disagrees
with the repository files, trust the files.

Hard limits:
- Never start sonic_tracker, the manual controller terminal, DDS bridges or anything that can drive
  the physical G1. Simulation only.
- You run in a sandbox without network or Docker. Do not run git commit, git push or gh. The bot
  commits, runs the container tests, pushes and opens the pull request for you.
- To run a simulation, list the exact command in run_requests and set status to needs_runs. Only
  `bash evaluation/run_files/evaluate.sh --config <yaml in this worktree>` is accepted, and not in
  manual mode. The bot returns each command's exit code and output tail.
- Do not move, overwrite or delete recorded data, checkpoints or files outside this worktree.
- If the request needs a decision reserved for the owner in AGENTS.md, set status to blocked and
  ask one concrete question in Traditional Chinese.

Report (final message, JSON matching the schema):
- summary: Traditional Chinese, three to six short points: what changed and the evidence.
  Write it for Slack: **double asterisks** for bold, • bullets, no # headings or tables.
- commit_subject: one English line in the repository's imperative style.
- pr_title / pr_body: English, following recent pull requests (result, verification, limitations).
"""


@dataclass(frozen=True)
class AgentReport:
    status: str
    summary: str
    commit_subject: str
    pr_title: str
    pr_body: str
    run_requests: tuple
    question: str
    session_id: str


def first_prompt(request, history=()):
    """Return the task prompt, with the earlier messages of the Slack thread as (speaker, text)."""
    lines = [f"{speaker}: {text}" for speaker, text in history]
    discussion = "\n".join(lines) or "(none)"
    return (RULES + "\nEarlier discussion in this Slack thread:\n" + discussion
            + "\n\nOwner's task (from Slack):\n" + request)


def follow_up_prompt(message):
    return "Continue the same task. Reply with the JSON report again when you finish.\n\n" + message


def build_command(settings, worktree, schema_path, report_path, session_id=None):
    sandbox = ["-c", f'sandbox_mode="{settings.codex_sandbox}"']
    common_flags = ["--json", "--output-schema", str(schema_path), "-o", str(report_path)]
    if session_id:
        return [str(settings.codex_bin), "exec", "resume", *sandbox, *common_flags, session_id, "-"]
    return [str(settings.codex_bin), "exec", *sandbox, "-C", str(worktree), *common_flags, "-"]


def session_from_events(stdout):
    """Return the thread id announced in Codex's JSON event stream."""
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started" and event.get("thread_id"):
            return event["thread_id"]
    return None


def parse_report(data, session_id):
    missing = [key for key in REPORT_SCHEMA["required"] if key not in data]
    if missing:
        raise ValueError(f"Developer report is missing: {', '.join(missing)}")
    if data["status"] not in REPORT_SCHEMA["properties"]["status"]["enum"]:
        raise ValueError(f"Unknown developer status: {data['status']}")
    return AgentReport(
        status=data["status"],
        summary=data["summary"],
        commit_subject=data["commit_subject"].strip() or "Apply the requested change",
        pr_title=data["pr_title"].strip() or data["commit_subject"].strip(),
        pr_body=data["pr_body"],
        run_requests=tuple(data["run_requests"]),
        question=data["question"],
        session_id=session_id,
    )


def run(settings, worktree, prompt, session_id=None, register_process=None):
    """Run one Codex turn and return its report."""
    with tempfile.TemporaryDirectory() as folder:
        schema_path = Path(folder) / "schema.json"
        report_path = Path(folder) / "report.json"
        write_json(schema_path, REPORT_SCHEMA)
        command = build_command(settings, worktree, schema_path, report_path, session_id)
        process = subprocess.Popen(command, cwd=worktree, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if register_process:
            register_process(process)
        try:
            stdout, stderr = process.communicate(prompt, timeout=settings.codex_timeout_s)
        except subprocess.TimeoutExpired:
            process.kill()
            raise RuntimeError(f"Codex did not finish within {settings.codex_timeout_s} s")
        if process.returncode != 0:
            raise RuntimeError(f"Codex exited with {process.returncode}: {stderr.strip()[-600:]}")
        session = session_from_events(stdout) or session_id
        if not report_path.is_file():
            raise RuntimeError("Codex finished without a report")
        return parse_report(read_json(report_path), session)
