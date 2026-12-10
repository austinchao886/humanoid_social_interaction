"""Persist Slack tasks so a restarted bot can report and resume them."""

from dataclasses import dataclass
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL,
    thread_ts TEXT NOT NULL,
    request TEXT NOT NULL,
    branch TEXT,
    worktree TEXT,
    codex_session TEXT,
    pr_number INTEGER,
    status TEXT NOT NULL,
    review_rounds INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    UNIQUE (channel, thread_ts)
);
CREATE TABLE IF NOT EXISTS seen_events (event_id TEXT PRIMARY KEY);
"""

# Statuses: queued, running, waiting_owner, review_passed, merged, failed, cancelled, interrupted.
ACTIVE_STATUSES = ("queued", "running")
FIELDS = ("id", "channel", "thread_ts", "request", "branch", "worktree", "codex_session",
          "pr_number", "status", "review_rounds", "created_at")


@dataclass
class Task:
    id: int
    channel: str
    thread_ts: str
    request: str
    branch: str
    worktree: str
    codex_session: str
    pr_number: int
    status: str
    review_rounds: int
    created_at: float


class TaskStore:
    def __init__(self, path):
        self.connection = sqlite3.connect(str(path), check_same_thread=False)
        self.connection.executescript(SCHEMA)

    def first_time_seen(self, event_id):
        """Record a Slack event id; return False when it was already handled."""
        with self.connection:
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO seen_events (event_id) VALUES (?)", (event_id,))
        return cursor.rowcount == 1

    def create(self, channel, thread_ts, request):
        with self.connection:
            cursor = self.connection.execute(
                "INSERT INTO tasks (channel, thread_ts, request, status, created_at) VALUES (?, ?, ?, ?, ?)",
                (channel, thread_ts, request, "queued", time.time()))
        return self.get(cursor.lastrowid)

    def get(self, task_id):
        row = self.connection.execute(
            f"SELECT {', '.join(FIELDS)} FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return Task(*row) if row else None

    def find_by_thread(self, channel, thread_ts):
        row = self.connection.execute(
            f"SELECT {', '.join(FIELDS)} FROM tasks WHERE channel = ? AND thread_ts = ?",
            (channel, thread_ts)).fetchone()
        return Task(*row) if row else None

    def update(self, task_id, **fields):
        unknown = set(fields) - set(FIELDS[4:])
        if unknown:
            raise ValueError(f"Unknown task fields: {sorted(unknown)}")
        assignments = ", ".join(f"{name} = ?" for name in fields)
        with self.connection:
            self.connection.execute(
                f"UPDATE tasks SET {assignments} WHERE id = ?", (*fields.values(), task_id))
        return self.get(task_id)

    def mark_interrupted(self):
        """Mark tasks left running by a previous process; return them."""
        rows = self.connection.execute(
            f"SELECT {', '.join(FIELDS)} FROM tasks WHERE status IN (?, ?)", ACTIVE_STATUSES).fetchall()
        tasks = [Task(*row) for row in rows]
        for task in tasks:
            self.update(task.id, status="interrupted")
        return tasks
