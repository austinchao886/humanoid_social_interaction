"""Persist tasks and Slack event ids across bot restarts."""
from pathlib import Path
import sqlite3
import tempfile
import unittest

from automation.scripts.task_store import TaskStore


class TaskStoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = TaskStore(Path(self.folder.name) / "tasks.sqlite")

    def tearDown(self):
        self.store.connection.close()
        self.folder.cleanup()

    def test_create_find_and_update(self):
        task = self.store.create("C1", "100.1", "Add a test")

        updated = self.store.update(task.id, branch="codex/agent-1-add", pr_number=7)

        self.assertEqual(task.status, "queued")
        self.assertEqual(self.store.find_by_thread("C1", "100.1").id, task.id)
        self.assertEqual(updated.pr_number, 7)
        self.assertIsNone(self.store.find_by_thread("C1", "999"))

    def test_thread_can_hold_a_new_task_after_the_last_one(self):
        first = self.store.create("C1", "100.1", "Add a test")
        self.store.update(first.id, status="merged")

        second = self.store.create("C1", "100.1", "Add another test")

        self.assertNotEqual(first.id, second.id)
        self.assertEqual(self.store.find_by_thread("C1", "100.1").id, second.id)

    def test_old_one_task_per_thread_table_is_migrated_with_its_rows(self):
        path = Path(self.folder.name) / "old.sqlite"
        old = sqlite3.connect(str(path))
        old.executescript("""
            CREATE TABLE tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT NOT NULL,
                thread_ts TEXT NOT NULL, request TEXT NOT NULL, branch TEXT, worktree TEXT,
                codex_session TEXT, pr_number INTEGER, status TEXT NOT NULL,
                review_rounds INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL,
                UNIQUE (channel, thread_ts));
            INSERT INTO tasks (channel, thread_ts, request, pr_number, status, created_at)
                VALUES ('C1', '5.0', 'old task', 51, 'merged', 1.0);""")
        old.commit()
        old.close()

        store = TaskStore(path)
        kept = store.find_by_thread("C1", "5.0")
        newer = store.create("C1", "5.0", "new task")
        store.connection.close()

        self.assertEqual((kept.id, kept.request, kept.pr_number), (1, "old task", 51))
        self.assertEqual(newer.id, 2)

    def test_update_rejects_unknown_or_identity_fields(self):
        task = self.store.create("C1", "100.1", "x")

        with self.assertRaises(ValueError):
            self.store.update(task.id, channel="C2")

    def test_events_are_handled_once(self):
        self.assertTrue(self.store.first_time_seen("Ev1"))
        self.assertFalse(self.store.first_time_seen("Ev1"))

    def test_restart_marks_active_tasks_interrupted(self):
        running = self.store.create("C1", "1", "a")
        self.store.update(running.id, status="running")
        done = self.store.create("C1", "2", "b")
        self.store.update(done.id, status="merged")

        interrupted = self.store.mark_interrupted()

        self.assertEqual([task.id for task in interrupted], [running.id])
        self.assertEqual(self.store.get(running.id).status, "interrupted")
        self.assertEqual(self.store.get(done.id).status, "merged")


if __name__ == "__main__":
    unittest.main()
