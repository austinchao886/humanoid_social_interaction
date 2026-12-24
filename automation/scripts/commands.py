"""Turn the owner's Slack messages into bot commands."""

from dataclasses import dataclass
import re

MERGE_WORDS = ("可以合併", "merge")
CANCEL_WORDS = ("停止", "取消", "cancel")
RESUME_WORDS = ("繼續", "continue")
DISCUSS_PREFIXES = ("討論", "discuss")
TASK_PREFIXES = ("任務", "task")


@dataclass(frozen=True)
class Command:
    kind: str  # new_task, discuss, ask_claude, merge, cancel, resume, follow_up, ignore
    text: str


def strip_mention(text, bot_user_id):
    return re.sub(rf"<@{re.escape(bot_user_id)}>", "", text).strip()


def mentions(text, user_id):
    """Return True when the Slack text mentions the user, for example <@U123>."""
    return bool(user_id) and f"<@{user_id}>" in text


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


def is_resume(text):
    return text.strip().lower() in RESUME_WORDS


def without_prefix(text, prefixes):
    """Return the text after a leading prefix and separator, or None when no prefix matches."""
    lowered = text.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return text[len(prefix):].lstrip(" :：")
    return None


def parse(text, *, in_task_thread, in_thread=None, to_claude=False):
    """Classify an owner message.

    Only a message starting with 任務 (or "task") starts a task; every other message outside a
    task thread is a discussion. A thread whose latest task is merged or cancelled is not a task
    thread, so it can hold a new task. A reply in a task thread continues that task. A discussion or
    reply addressed to Claude becomes a read-only question for Claude; task, merge, stop and
    resume commands keep their meaning.
    """
    command = classify(text, in_task_thread=in_task_thread, in_thread=in_thread)
    if to_claude and command.kind in ("discuss", "follow_up"):
        return Command("ask_claude", command.text)
    return command


def classify(text, *, in_task_thread, in_thread=None):
    if in_thread is None:
        in_thread = in_task_thread
    cleaned = text.strip()
    if not cleaned:
        return Command("ignore", "")
    discussion = without_prefix(cleaned, DISCUSS_PREFIXES)
    if discussion is not None:
        return Command("discuss", discussion)
    if not in_task_thread:
        request = without_prefix(cleaned, TASK_PREFIXES)
        if request:
            return Command("new_task", request)
        return Command("discuss", cleaned)
    lowered = cleaned.lower()
    if any(lowered.startswith(word) for word in MERGE_WORDS):
        return Command("merge", cleaned)
    if any(lowered.startswith(word) for word in CANCEL_WORDS):
        return Command("cancel", cleaned)
    if is_resume(cleaned):
        return Command("resume", cleaned)
    return Command("follow_up", cleaned)


def branch_slug(text, limit=32):
    """Return a lowercase ASCII slug for a branch name, or 'task' when none remains."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    slug = "-".join(words)[:limit].strip("-")
    return slug or "task"
