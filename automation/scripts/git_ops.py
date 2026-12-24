"""Git and GitHub steps the bot performs outside the developer sandbox."""

from pathlib import Path
import subprocess
import time

CONFLICT_MARKERS = ("<<<<<<< ", ">>>>>>> ")


class GitError(RuntimeError):
    pass


def git(args, cwd, check=True):
    completed = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and completed.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {completed.stderr.strip()[-600:]}")
    return completed.stdout.strip()


def gh(args, cwd):
    completed = subprocess.run(["gh", *args], cwd=cwd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise GitError(f"gh {' '.join(args)} failed: {completed.stderr.strip()[-600:]}")
    return completed.stdout.strip()


def create_worktree(repository, worktree_root, branch):
    path = Path(worktree_root) / branch.replace("/", "-")
    path.parent.mkdir(parents=True, exist_ok=True)
    git(["fetch", "-q", "origin", "main"], repository)
    git(["worktree", "add", "-q", "-b", branch, str(path), "origin/main"], repository)
    return path


def fetch_main(repository):
    """Update origin/main; keep the last fetched revision when the network is unavailable."""
    git(["fetch", "-q", "origin", "main"], repository, check=False)


def read_from_main(repository, path):
    """Return a file's text on origin/main, or an empty string when main does not have it."""
    return git(["show", f"origin/main:{path}"], repository, check=False)


def has_changes(worktree):
    return bool(git(["status", "--porcelain"], worktree))


def commit_all(worktree, subject):
    git(["add", "-A"], worktree)
    git(["commit", "-q", "-m", subject], worktree)
    return git(["rev-parse", "HEAD"], worktree)


def changed_against_main(worktree):
    return git(["diff", "--name-only", "origin/main...HEAD"], worktree).splitlines()


def forbidden_files(paths):
    """Return committed paths the workspace rules forbid."""
    return [path for path in paths if path.endswith((".patch", ".diff"))]


def push(worktree, branch):
    git(["push", "-q", "-u", "origin", branch], worktree)


def open_pull_request(worktree, branch, title, body):
    url = gh(["pr", "create", "--base", "main", "--head", branch, "--title", title, "--body", body], worktree)
    return int(url.rstrip("/").rsplit("/", 1)[-1])


def merge_main(worktree):
    """Merge origin/main; return the conflicted paths (empty when the merge committed)."""
    git(["fetch", "-q", "origin", "main"], worktree)
    result = subprocess.run(["git", "merge", "--no-edit", "origin/main"], cwd=worktree,
                            capture_output=True, text=True)
    if result.returncode == 0:
        return []
    conflicted = git(["diff", "--name-only", "--diff-filter=U"], worktree).splitlines()
    if not conflicted:
        raise GitError(f"git merge failed: {result.stderr.strip()[-600:]}")
    return conflicted


def files_with_markers(worktree, paths):
    marked = []
    for path in paths:
        file = Path(worktree) / path
        if not file.is_file():
            continue
        text = file.read_text(errors="replace")
        if any(line.startswith(CONFLICT_MARKERS) for line in text.splitlines()):
            marked.append(path)
    return marked


def pull_request_state(worktree, number, attempts=12, wait_s=5):
    """Return (is_draft, mergeable), waiting while GitHub still computes mergeability."""
    for _ in range(attempts):
        state = gh(["pr", "view", str(number), "--json", "isDraft,mergeable", "-q",
                    '"\\(.isDraft) \\(.mergeable)"'], worktree)
        is_draft, mergeable = state.split()
        if mergeable != "UNKNOWN":
            break
        time.sleep(wait_s)
    return is_draft, mergeable


def pull_request_state_on_github(repository, number):
    """Return OPEN, CLOSED or MERGED for a pull request."""
    return gh(["pr", "view", str(number), "--json", "state", "-q", ".state"], repository)


def merge_pull_request(worktree, number):
    is_draft, mergeable = pull_request_state(worktree, number)
    if is_draft == "true":
        gh(["pr", "ready", str(number)], worktree)
    if mergeable == "CONFLICTING":
        raise GitError(f"PR #{number} conflicts with main")
    gh(["pr", "merge", str(number), "--merge"], worktree)
    merged = gh(["pr", "view", str(number), "--json", "state", "-q", ".state"], worktree)
    if merged != "MERGED":
        raise GitError(f"PR #{number} is {merged} after the merge request")
