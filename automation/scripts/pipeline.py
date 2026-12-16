"""Drive one Slack task: develop, test, open a PR, review, fix, and merge on request.

The Slack client, agents and git steps are passed in, so tests can replace them.
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

from automation.scripts import commands, dev_agent, git_ops, media, reviewer, run_requests

# Each message is posted by the Codex or the Claude Slack app. Codex's own words inside the
# bot's fixed text keep a label; Claude's messages are labelled only when one app posts both.
CODEX = "codex"
CLAUDE = "claude"
CODEX_LABEL = "🛠 Codex："
CLAUDE_LABEL = "🔍 Claude："
UNREVIEWED_MERGE_WARNING = "提醒：這個 PR 最近一次審核沒有通過（或還沒審核）。照你的指示繼續同步 main、測試並合併。"
RUN_LIMIT_QUESTION = "模擬執行次數已達上限，要繼續跑嗎？"


def developer_text(report):
    """Return the developer's question or summary, labelled unless the bot wrote it."""
    text = report.question or report.summary
    if text == RUN_LIMIT_QUESTION:
        return text
    return CODEX_LABEL + text


@dataclass
class Tools:
    develop: Callable = dev_agent.run
    review: Callable = reviewer.run
    run_command: Callable = run_requests.run
    git: object = git_ops


class TaskPipeline:
    """notify(task, text, broadcast=False, speaker=CODEX) posts in the task thread as the Codex or
    Claude app. Broadcast messages (a new PR, a review verdict, a question for the owner, a merge)
    also appear in the channel.
    share_files(task, paths, comment) uploads videos and figures to the task thread."""

    def __init__(self, settings, store, notify, owner_id, tools=None, share_files=None):
        self.settings = settings
        self.store = store
        self.notify = notify
        self.share_files = share_files
        self.owner_id = owner_id
        self.tools = tools or Tools()
        self.current_process = None
        self.last_test_summary = ""

    # ----- entry points -------------------------------------------------------------------

    def start(self, task):
        slug = commands.branch_slug(task.request)
        branch = f"{self.settings.branch_prefix}{task.id}-{slug}"
        worktree = self.tools.git.create_worktree(self.settings.repository, self.settings.worktree_root, branch)
        task = self.store.update(task.id, branch=branch, worktree=str(worktree), status="running")
        self.notify(task, f"開始處理，branch `{branch}`。")
        report = self.develop(task, dev_agent.first_prompt(task.request))
        self.deliver(task.id, report)

    def follow_up(self, task, message):
        task = self.store.update(task.id, status="running", review_rounds=0)
        report = self.develop(task, dev_agent.follow_up_prompt("Owner: " + message))
        self.deliver(task.id, report)

    def resume(self, task):
        if not task.branch:
            self.start(task)
            return
        self.follow_up(task, "The bot restarted. Continue where you stopped.")

    def merge(self, task):
        if not task.pr_number:
            self.notify(task, "這個任務還沒有 PR，沒有東西可以合併。")
            return
        if task.status != "review_passed":
            self.notify(task, UNREVIEWED_MERGE_WARNING, broadcast=True, speaker=CLAUDE)
        task = self.store.update(task.id, status="running")
        worktree = Path(task.worktree)
        conflicted = self.tools.git.merge_main(worktree)
        if conflicted:
            report = self.develop(task, dev_agent.follow_up_prompt(
                "Merging origin/main produced conflicts in: " + ", ".join(conflicted)
                + ". Resolve them keeping both sides' intent, remove every conflict marker, and report."))
            if report.status != "done" or self.tools.git.files_with_markers(worktree, conflicted):
                self.ask_owner(task, "合併 main 時有衝突，開發 Agent 沒能解決，需要你看一下。")
                return
            self.tools.git.commit_all(worktree, f"Merge origin/main into {task.branch}")
        passed, summary = self.run_tests(task)
        if not passed:
            self.ask_owner(task, "同步 main 之後測試沒過，先不合併：\n" + summary)
            return
        self.tools.git.push(worktree, task.branch)
        self.tools.git.merge_pull_request(worktree, task.pr_number)
        self.tools.git.remove_worktree(self.settings.repository, worktree, task.branch)
        self.store.update(task.id, status="merged")
        self.notify(task, f"PR #{task.pr_number} 已同步 main、測試通過並合併。", broadcast=True)

    # ----- steps --------------------------------------------------------------------------

    def develop(self, task, prompt):
        """Run the developer until it stops asking for simulation runs."""
        report = self.call_developer(task, prompt)
        for _ in range(self.settings.max_run_rounds):
            if report.status != "needs_runs":
                return report
            results = self.execute_requests(task, report.run_requests)
            report = self.call_developer(task, dev_agent.follow_up_prompt(results))
        if report.status == "needs_runs":
            return dev_agent.AgentReport("blocked", report.summary, report.commit_subject, report.pr_title,
                                         report.pr_body, (), RUN_LIMIT_QUESTION,
                                         report.session_id)
        return report

    def call_developer(self, task, prompt):
        current = self.store.get(task.id)
        report = self.tools.develop(self.settings, Path(current.worktree), prompt,
                                    session_id=current.codex_session, register_process=self.track)
        self.store.update(task.id, codex_session=report.session_id)
        return report

    def execute_requests(self, task, requests):
        lines = []
        for request in requests:
            try:
                command = run_requests.validate(request, self.settings.run_request_patterns, Path(task.worktree))
            except ValueError as error:
                lines.append(f"REFUSED {request}: {error}")
                continue
            self.notify(task, f"執行模擬：`{command}`")
            started = time.time() - 1.0  # File timestamps can trail the system clock slightly.
            result = self.tools.run_command(command, Path(task.worktree), self.settings.run_timeout_s)
            lines.append(f"$ {result.command}\nexit {result.returncode}\n{result.output_tail}")
            produced = media.new_media(Path(task.worktree), started)
            self.share(task, produced, f"模擬結果：`{command}`（exit {result.returncode}）")
        return "Results of your run requests:\n\n" + "\n\n".join(lines)

    def run_tests(self, task):
        result = self.tools.run_command(self.settings.test_command, Path(task.worktree),
                                        self.settings.test_timeout_s)
        return result.returncode == 0, result.output_tail

    def deliver(self, task_id, report):
        """Commit, test, publish and review until approved or the owner is needed."""
        while True:
            task = self.store.get(task_id)
            if task.status == "cancelled":
                return
            if report.status == "blocked":
                self.ask_owner(task, developer_text(report))
                return
            worktree = Path(task.worktree)
            if self.tools.git.has_changes(worktree):
                self.tools.git.commit_all(worktree, report.commit_subject)
            if not self.tools.git.changed_against_main(worktree):
                self.ask_owner(task, "開發 Agent 沒有產生任何變更：\n" + CODEX_LABEL + report.summary)
                return
            report, ready = self.fix_until_tests_pass(task, report)
            if not ready:
                return
            self.publish(task, report)
            task = self.store.get(task_id)
            review = self.tools.review(self.settings, worktree, self.last_test_summary)
            self.notify(task, reviewer.format_for_slack(review), broadcast=True, speaker=CLAUDE)
            if review.verdict == "approve":
                self.store.update(task.id, status="review_passed")
                self.notify(task, f"<@{self.owner_id}> PR #{task.pr_number} 審核通過，回覆「可以合併」就會同步 main、測試後合併。",
                            broadcast=True, speaker=CLAUDE)
                return
            if task.review_rounds >= self.settings.max_review_rounds:
                self.ask_owner(task, f"已來回修正 {task.review_rounds} 次仍未通過審核，需要你決定。")
                return
            self.store.update(task.id, review_rounds=task.review_rounds + 1)
            report = self.develop(task, dev_agent.follow_up_prompt(reviewer.format_for_developer(review)))

    def fix_until_tests_pass(self, task, report):
        worktree = Path(task.worktree)
        for attempt in range(self.settings.max_test_fix_rounds + 1):
            problems = self.tools.git.forbidden_files(self.tools.git.changed_against_main(worktree))
            if problems:
                passed, summary = False, "Remove forbidden patch/diff files: " + ", ".join(problems)
            else:
                passed, summary = self.run_tests(task)
            self.last_test_summary = summary
            if passed:
                return report, True
            if attempt == self.settings.max_test_fix_rounds:
                break
            report = self.develop(task, dev_agent.follow_up_prompt(
                "The container tests failed. Fix the cause and report again:\n" + summary))
            if report.status == "blocked":
                self.ask_owner(task, developer_text(report))
                return report, False
            if self.tools.git.has_changes(worktree):
                self.tools.git.commit_all(worktree, report.commit_subject)
        self.ask_owner(task, "測試一直沒通過，先停在這裡：\n```" + self.last_test_summary[-1500:] + "```")
        return report, False

    def publish(self, task, report):
        worktree = Path(task.worktree)
        self.tools.git.push(worktree, task.branch)
        if task.pr_number:
            self.notify(task, f"已更新 PR #{task.pr_number}：\n{CODEX_LABEL}{report.summary}")
            return
        body = report.pr_body + f"\n\nOpened by the Slack developer agent for task {task.id}."
        number = self.tools.git.open_pull_request(worktree, task.branch, report.pr_title, body)
        self.store.update(task.id, pr_number=number)
        self.notify(task, f"開了 PR #{number}，交給審核：\n{CODEX_LABEL}{report.summary}", broadcast=True)
        changed = self.tools.git.changed_against_main(worktree)
        self.share(task, media.committed_media(worktree, changed), f"PR #{number} 裡的影片和圖")

    def share(self, task, paths, comment):
        if paths and self.share_files:
            self.share_files(task, paths, comment)

    def ask_owner(self, task, text):
        self.store.update(task.id, status="waiting_owner")
        self.notify(task, f"<@{self.owner_id}> {text}", broadcast=True)

    def track(self, process):
        self.current_process = process

    def cancel_running(self):
        process = self.current_process
        if process is not None and process.poll() is None:
            process.terminate()
