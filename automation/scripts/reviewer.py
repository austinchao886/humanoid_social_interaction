"""Ask Claude Code to review a task branch against AGENTS.md and return its verdict."""

from dataclasses import dataclass
import json
import re
import subprocess

ALLOWED_TOOLS = ("Read", "Grep", "Glob", "Bash(git diff:*)", "Bash(git log:*)", "Bash(git show:*)",
                 "Bash(git status:*)")

PROMPT = """You are the reviewer for this humanoid motion workspace. Review the changes on this
branch against origin/main (`git diff origin/main...HEAD`). Read AGENTS.md and ARCHITECTURE.md
first and enforce them, in particular:
- module boundaries (dependencies only go down; Data Collection and Motion Models never import each
  other; common imports no workspace module);
- no .patch or .diff files, no sys.path or importlib tricks, no references to socialnav_humanoid_ws;
- JSON through common read_json/write_json, no long inline Python in run_files/*.sh, tests for every
  new scripts/*.py in the same change, generic settings not hard-coded to one skill;
- project memory: when the change alters the project status, settles a decision or rules out an
  approach, STATUS.md or DECISIONS.md is updated in the same change, matches the evidence and leaves
  no outdated line; do not ask for an update otherwise;
- correctness bugs and anything that could drive physical hardware.

Container test results for this revision:
{tests}

Reply with only one JSON object:
{{"verdict": "approve" or "changes",
  "summary": "Traditional Chinese, one or two sentences",
  "findings": [{{"file": "path", "line": 0, "problem": "Traditional Chinese",
                 "fix": "English instruction for the developer agent"}}]}}
Use "changes" only for problems that must be fixed before merging. List minor notes as findings
with verdict "approve".
"""


@dataclass(frozen=True)
class Review:
    verdict: str
    summary: str
    findings: tuple


def build_command(settings, prompt):
    return [str(settings.claude_bin), "-p", prompt, "--output-format", "json",
            "--allowedTools", *ALLOWED_TOOLS]


def extract_json(text):
    """Return the last JSON object in a reply, allowing surrounding prose or code fences."""
    candidates = re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in reversed(candidates):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError("Reviewer reply contains no JSON object")


def parse_review(data):
    if data.get("verdict") not in ("approve", "changes"):
        raise ValueError(f"Unknown review verdict: {data.get('verdict')}")
    findings = tuple(data.get("findings") or ())
    return Review(data["verdict"], data.get("summary", ""), findings)


def run(settings, worktree, test_summary):
    prompt = PROMPT.format(tests=test_summary)
    completed = subprocess.run(build_command(settings, prompt), cwd=worktree, capture_output=True,
                               text=True, timeout=settings.review_timeout_s)
    if completed.returncode != 0:
        raise RuntimeError(f"Reviewer exited with {completed.returncode}: {completed.stderr.strip()[-600:]}")
    envelope = json.loads(completed.stdout)
    return parse_review(extract_json(envelope.get("result", "")))


def format_for_slack(review):
    title = "審核通過" if review.verdict == "approve" else "需要修改"
    lines = [f"*{title}*：{review.summary}"]
    for finding in review.findings:
        location = finding.get("file", "")
        if finding.get("line"):
            location += f":{finding['line']}"
        lines.append(f"• `{location}` {finding.get('problem', '')}")
    return "\n".join(lines)


def format_for_developer(review):
    lines = ["The reviewer requested these changes. Fix each one, then report again:"]
    for finding in review.findings:
        lines.append(f"- {finding.get('file', '')}:{finding.get('line', '')} {finding.get('fix', '')}")
    return "\n".join(lines)
