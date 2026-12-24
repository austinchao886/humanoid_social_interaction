"""Slack Socket Mode bot: the owner posts tasks, Codex develops, Claude reviews.

Every message the owner posts in the task channel is handled; no mention is needed. The Codex
Slack app receives the messages and posts development progress. When a Claude app token is saved,
reviews and merge notes are posted by the Claude app; otherwise the Codex app posts them labelled.
Every reply stays in the thread of the owner's message, so the channel lists one line per topic.
A thread can hold several tasks one after another: once its latest task is merged or cancelled, a
reply is a discussion again and a 任務 message starts a new task on a new branch.
A discussion or task-thread reply that mentions the Claude app is answered by a read-only Claude
Code turn. Every post is converted from GitHub Markdown to Slack mrkdwn.

Run from the workspace root on the host:
    python3 -m automation.scripts.slack_bot
"""

import json
import logging
import queue
import subprocess
import threading

from automation.scripts import commands, git_ops, reviewer
from automation.scripts.pipeline import CLAUDE, CLAUDE_LABEL, CODEX, CODEX_LABEL, TaskPipeline
from automation.scripts.settings import load_secrets, load_settings
from automation.scripts.slack_format import SLACK_STYLE_HINT, to_mrkdwn
from automation.scripts.task_store import ACTIVE_STATUSES, CLOSED_STATUSES, TaskStore

LOG = logging.getLogger("humanoid-agents")
DISCUSS_TIMEOUT_S = 300
HISTORY_LIMIT = 30
STATUS_ON_GITHUB = {"MERGED": "merged", "CLOSED": "cancelled"}
PROJECT_DOCS = ("AGENTS.md", "ARCHITECTURE.md", "STATUS.md", "DECISIONS.md")


def project_docs(repository):
    """Return the project rules and shared memory as merged on origin/main."""
    git_ops.fetch_main(repository)
    sections = []
    for name in PROJECT_DOCS:
        text = git_ops.read_from_main(repository, name)
        if text:
            sections.append(f"--- {name} ---\n{text}")
        else:
            LOG.warning("%s is missing on origin/main", name)
    return "\n\n".join(sections)


def discussion_prompt(docs, history, text):
    """Build the read-only planning prompt from the project docs and earlier thread messages."""
    lines = [f"{speaker}: {message}" for speaker, message in history]
    return ("你是開發 Agent Codex 的討論模式。只討論計畫、回答問題，不要修改檔案或宣稱已實作。"
            "用繁體中文簡短回覆，講清楚建議和驗收條件。使用者要開始實作時，提醒他在這個 thread 回覆一則「任務：」開頭的訊息。"
            "使用者說「記下來」時，列出要寫進 STATUS.md 或 DECISIONS.md 的文字，並提醒他在這個 thread 用「任務：」回覆來存檔。"
            + SLACK_STYLE_HINT + "\n"
            "專案規範、目前狀態與過去的決定：\n" + docs
            + "\n\n這個 thread 先前的對話：\n" + ("\n".join(lines) or "（無）")
            + "\n\n使用者：" + text)


def claude_prompt(history, text):
    """Build the read-only prompt for a question addressed to Claude."""
    lines = [f"{speaker}: {message}" for speaker, message in history]
    return ("你是 Claude，負責維護這個 workspace 的 code base 品質和審核 PR；開發由 Codex 負責。"
            "回答前需要時先讀 AGENTS.md、ARCHITECTURE.md 和相關程式，可以用 git log/diff/show 查歷史。"
            "目前狀態和過去的決定用 git show origin/main:STATUS.md 和 git show origin/main:DECISIONS.md 讀。"
            "你只能讀，不要修改檔案或宣稱已實作。用繁體中文簡短回覆，先講結論，三到六點。"
            + SLACK_STYLE_HINT + "\n"
            "\n這個 thread 先前的對話：\n" + ("\n".join(lines) or "（無）")
            + "\n\n使用者：" + text)


def discuss(settings, text, history=()):
    """Answer a planning question with a read-only Codex turn."""
    docs = project_docs(settings.repository)
    completed = subprocess.run(
        [str(settings.codex_bin), "exec", "--ephemeral", "-c", 'sandbox_mode="read-only"', "-"],
        cwd=settings.repository, input=discussion_prompt(docs, history, text), text=True,
        capture_output=True, timeout=DISCUSS_TIMEOUT_S)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip()[-400:])
    return completed.stdout.strip()[:3500]


def ask_claude(settings, text, history=()):
    """Answer a question addressed to Claude with a read-only Claude Code turn."""
    git_ops.fetch_main(settings.repository)
    completed = subprocess.run(
        reviewer.build_command(settings, claude_prompt(history, text)), cwd=settings.repository,
        capture_output=True, text=True, timeout=DISCUSS_TIMEOUT_S)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip()[-400:])
    return json.loads(completed.stdout).get("result", "").strip()[:3500]


def labelled(text, speaker, claude_app_available):
    """Return the text to post; Claude's words get a label when the Codex app posts them."""
    if speaker == CLAUDE and not claude_app_available:
        return CLAUDE_LABEL + text
    return text


def history_speaker(message):
    """Name the author of an earlier thread message for the discussion prompt."""
    if not message.get("bot_id"):
        return "使用者"
    return message.get("bot_profile", {}).get("name") or "Bot"


def recent_messages(messages, exclude_ts, limit=HISTORY_LIMIT):
    """Return the thread's first message and its latest ones, without the message being answered.

    Slack lists a thread oldest first. The first message names the topic, and the latest messages
    hold the current state of the discussion.
    """
    earlier = [message for message in messages if message.get("ts") != exclude_ts]
    if len(earlier) <= limit:
        return earlier
    return earlier[:1] + earlier[-(limit - 1):]


def refresh_task_status(store, repository, task):
    """Mark a task merged or cancelled when its PR was merged or closed outside Slack."""
    if task is None or not task.pr_number:
        return task
    if task.status in CLOSED_STATUSES or task.status in ACTIVE_STATUSES:
        return task
    try:
        state = git_ops.pull_request_state_on_github(repository, task.pr_number)
    except git_ops.GitError as error:  # Offline: keep the stored status.
        LOG.warning("Could not read PR #%s on GitHub: %s", task.pr_number, error)
        return task
    status = STATUS_ON_GITHUB.get(state)
    if status is None:
        return task
    return store.update(task.id, status=status)


class SlackBot:
    def __init__(self, settings, secrets):
        from slack_sdk import WebClient
        from slack_sdk.socket_mode import SocketModeClient

        self.settings = settings
        self.owner_id = secrets["owner_id"]
        self.channel_id = secrets["channel_id"]
        self.web = WebClient(token=secrets["bot_token"], timeout=30)
        claude_token = secrets.get("claude_bot_token")
        self.claude_web = WebClient(token=claude_token, timeout=30) if claude_token else None
        self.bot_user_id = self.web.auth_test()["user_id"]
        self.claude_user_id = self.claude_app_user_id()
        self.socket = SocketModeClient(app_token=secrets["app_token"], web_client=self.web)
        settings.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.store = TaskStore(settings.state_file)
        self.pipeline = TaskPipeline(settings, self.store, self.post_to_task, self.owner_id,
                                     share_files=self.upload_to_task)
        self.work = queue.Queue()

    def claude_app_user_id(self):
        """Return the Claude app's bot user, so mentions of it can be routed to Claude."""
        if self.claude_web is None:
            return None
        try:
            return self.claude_web.auth_test()["user_id"]
        except Exception as error:  # A bad Claude token must not stop the Codex app.
            LOG.warning("Claude app token rejected; @Claude goes to Codex: %s", error)
            return None

    def post(self, channel, thread_ts, text, speaker=CODEX):
        """Reply in the thread. A failed post is logged and never stops the caller."""
        text = to_mrkdwn(text)
        if speaker == CLAUDE and self.claude_web is not None:
            try:
                self.claude_web.chat_postMessage(channel=channel, thread_ts=thread_ts, text=text[:3900])
                return
            except Exception as error:  # For example the Claude app is not in the channel yet.
                LOG.warning("Claude app could not post, using the Codex app: %s", error)
        try:
            self.web.chat_postMessage(channel=channel, thread_ts=thread_ts,
                                      text=labelled(text, speaker, False)[:3900])
        except Exception as error:  # For example the owner deleted the thread's first message.
            LOG.error("Could not post in thread %s: %s", thread_ts, error)

    def thread_history(self, channel, thread_ts, exclude_ts):
        """Return (speaker, text) for the thread's messages before the one being answered."""
        messages = []
        cursor = None
        while True:
            arguments = {"channel": channel, "ts": thread_ts, "limit": 200}
            if cursor:
                arguments["cursor"] = cursor
            page = self.web.conversations_replies(**arguments)
            messages.extend(page.get("messages", []))
            cursor = page.get("response_metadata", {}).get("next_cursor")
            if not cursor:
                break
        recent = recent_messages(messages, exclude_ts)
        return [(history_speaker(message), message.get("text", "")) for message in recent]

    def upload_to_task(self, task, paths, comment):
        """Upload videos and figures to the task thread; report instead of failing the task."""
        uploads = [{"file": str(path), "title": path.name} for path in paths]
        try:
            self.web.files_upload_v2(channel=task.channel, thread_ts=task.thread_ts, file_uploads=uploads,
                                     initial_comment=to_mrkdwn(f"[任務 {task.id}] {comment}"))
        except Exception as error:  # A missing files:write scope must not stop the task.
            LOG.warning("Upload failed: %s", error)
            names = ", ".join(path.name for path in paths)
            self.post_to_task(task, f"{comment}：{names}（上傳失敗，請確認 Slack app 有 files:write 權限）")

    def post_to_task(self, task, text, speaker=CODEX):
        self.post(task.channel, task.thread_ts, f"[任務 {task.id}] {text}", speaker)

    def receive(self, client, request):
        from slack_sdk.socket_mode.response import SocketModeResponse

        client.send_socket_mode_response(SocketModeResponse(envelope_id=request.envelope_id))
        if request.type != "events_api":
            return
        event = request.payload.get("event", {})
        accepted = commands.is_owner_message(event, self.owner_id, self.channel_id)
        LOG.info("Event %s/%s in %s from %s: %s", event.get("type"), event.get("subtype", "-"),
                 event.get("channel"), event.get("user") or event.get("bot_id"),
                 "accepted" if accepted else "ignored")
        if not accepted:
            return
        if not self.store.first_time_seen(request.payload["event_id"]):
            return
        self.dispatch(event)

    def dispatch(self, event):
        channel = event["channel"]
        message_ts = event["ts"]
        thread_ts = event.get("thread_ts") or message_ts
        latest = self.store.find_by_thread(channel, thread_ts) if event.get("thread_ts") else None
        latest = refresh_task_status(self.store, self.settings.repository, latest)
        task = latest if latest is not None and latest.status not in CLOSED_STATUSES else None
        raw_text = event.get("text", "")
        to_claude = commands.mentions(raw_text, self.claude_user_id)
        text = commands.strip_mention(raw_text, self.bot_user_id)
        if to_claude:
            text = commands.strip_mention(text, self.claude_user_id)
        command = commands.parse(text, in_task_thread=task is not None, in_thread="thread_ts" in event,
                                 to_claude=to_claude)
        if task is None and latest is not None and latest.status == "cancelled" and commands.is_resume(text):
            command = commands.Command("resume", text)
            task = latest
        if command.kind == "ignore":
            return
        if command.kind == "cancel":
            self.store.update(task.id, status="cancelled")
            self.pipeline.cancel_running()
            self.post_to_task(task, "已停止。branch 和 PR 保留。回覆「繼續」接著做，或用「任務：」在這個 thread 開新任務。")
            return
        if command.kind == "follow_up" and commands.without_prefix(text, commands.TASK_PREFIXES) is not None:
            self.post_to_task(task, f"這個 thread 的任務 {task.id} 還沒結束（{task.status}），"
                                    "這則當成它的補充指示。要開新任務，請先合併或回覆「停止」。")
        if command.kind == "new_task":
            task = self.store.create(channel, thread_ts, command.text)
            self.post_to_task(task, "收到，排入佇列。")
        self.work.put((command, channel, thread_ts, message_ts, task))

    def handle(self, command, channel, thread_ts, message_ts, task):
        if command.kind == "discuss":
            answer = discuss(self.settings, command.text, self.thread_history(channel, thread_ts, message_ts))
            self.post(channel, thread_ts, CODEX_LABEL + answer)
        elif command.kind == "ask_claude":
            answer = ask_claude(self.settings, command.text, self.thread_history(channel, thread_ts, message_ts))
            self.post(channel, thread_ts, answer, speaker=CLAUDE)
        elif command.kind == "new_task":
            if self.store.get(task.id).status != "cancelled":
                self.pipeline.start(task, self.thread_history(channel, thread_ts, message_ts))
        elif command.kind == "merge":
            self.pipeline.merge(task)
        elif command.kind == "resume":
            self.pipeline.resume(self.store.get(task.id))
        elif command.kind == "follow_up":
            self.pipeline.follow_up(self.store.get(task.id), command.text)

    def worker(self):
        while True:
            command, channel, thread_ts, message_ts, task = self.work.get()
            try:
                self.handle(command, channel, thread_ts, message_ts, task)
            except Exception as error:  # Report every failure in the thread and keep serving.
                LOG.exception("Task step failed")
                if task is not None and self.store.get(task.id).status == "cancelled":
                    continue
                if task is not None:
                    self.store.update(task.id, status="failed")
                self.post(channel, thread_ts, f"<@{self.owner_id}> 這一步失敗了：{str(error)[:800]}")

    def announce_interrupted(self):
        for task in self.store.mark_interrupted():
            self.post_to_task(task, "服務重新啟動，這個任務中斷了。回覆「繼續」接著做。")

    def serve(self):
        self.announce_interrupted()
        threading.Thread(target=self.worker, daemon=True).start()
        self.socket.socket_mode_request_listeners.append(self.receive)
        self.socket.connect()
        LOG.info("Connected as %s; Claude app %s", self.bot_user_id,
                 f"configured as {self.claude_user_id}" if self.claude_user_id else "not configured")
        threading.Event().wait()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_settings()
    SlackBot(settings, load_secrets(settings.secrets_file)).serve()


if __name__ == "__main__":
    main()
