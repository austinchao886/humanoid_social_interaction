"""Turn the owner's Slack messages into bot commands."""

from dataclasses import dataclass
import re

MERGE_WORDS = ("可以合併", "merge")
CANCEL_WORDS = ("停止", "取消", "cancel")
RESUME_WORDS = ("繼續", "continue")
DISCUSS_PREFIXES = ("討論", "discuss")


@dataclass(frozen=True)
class Command:
    kind: str  # new_task, discuss, merge, cancel, resume, follow_up, ignore
    text: str


def strip_mention(text, bot_user_id):
    return re.sub(rf"<@{re.escape(bot_user_id)}>", "", text).strip()


def is_owner_message(event, owner_id, channel_id):
    """Accept only the owner's own new messages in the task channel.

    The bot subscribes to message events, so no mention is needed. Edits, deletions, joins and
    every bot or other user are ignored.
    """
    return (event.get("type") == "message"
            and "subtype" not in event
            and not event.get("bot_id")
            and event.get("user") == owner_id
            and event.get("channel") == channel_id)


def parse(text, *, in_task_thread, in_thread=None):
    """Classify an owner message.

    A top-level message starts a task. A reply in a task thread continues that task. A reply in
    any other thread continues the discussion there.
    """
    if in_thread is None:
        in_thread = in_task_thread
    cleaned = text.strip()
    if not cleaned:
        return Command("ignore", "")
    lowered = cleaned.lower()
    for prefix in DISCUSS_PREFIXES:
        if lowered.startswith(prefix):
            return Command("discuss", cleaned[len(prefix):].lstrip(" :："))
    if not in_thread:
        return Command("new_task", cleaned)
    if not in_task_thread:
        return Command("discuss", cleaned)
    if any(lowered.startswith(word) for word in MERGE_WORDS):
        return Command("merge", cleaned)
    if any(lowered.startswith(word) for word in CANCEL_WORDS):
        return Command("cancel", cleaned)
    if any(lowered == word for word in RESUME_WORDS):
        return Command("resume", cleaned)
    return Command("follow_up", cleaned)


def branch_slug(text, limit=32):
    """Return a lowercase ASCII slug for a branch name, or 'task' when none remains."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    slug = "-".join(words)[:limit].strip("-")
    return slug or "task"
