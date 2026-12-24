# Slack task automation

The owner posts a task in Slack. A Codex developer agent implements it in its own worktree.
The bot commits the change, runs the container tests, pushes the branch and opens a pull
request. A Claude Code reviewer then checks the change against [AGENTS.md](../AGENTS.md).
Requested changes go back to the developer, up to three review rounds. The owner decides
when to merge.

This directory is development tooling, not a robot module. It imports only `common`, and it
calls workspace commands as subprocesses.

## What happens to a task

1. **Post the task.** The owner posts a message starting with `任務：` in the configured
   channel, for example `任務：Add a 30° rear-exhibit scenario to the invitation evaluation`, or
   replies with one in the thread where the plan was discussed. No mention is needed. Codex
   receives the thread's earlier messages with the request, and is told to read `STATUS.md` and
   `DECISIONS.md` and trust the repository where an old message disagrees. The bot creates the branch `codex/agent-<id>-<slug>` from
   `origin/main` in `~/Documents/.worktrees/agent-tasks/`.
2. **Develop.** Codex works in a `workspace-write` sandbox with no network and no Docker. It
   cannot commit, push or reach the robot. To run a simulation it asks for
   `bash evaluation/run_files/evaluate.sh --config <yaml>`. The bot runs only commands that match
   `run_request_patterns` in [config/config.yaml](config/config.yaml), and refuses manual
   (browser-driven) trials. `evaluate.sh` runs its containers with `--network=none`.
3. **Test.** The bot runs [run_files/run_tests.sh](run_files/run_tests.sh). This runs every
   module's tests and imports every `scripts/*.py`, read-only and offline in the SONIC image.
   Failures go back to Codex twice. After that, the bot asks the owner. A committed `.patch` or
   `.diff` file counts as a failure.
4. **Publish and review.** The bot pushes the branch and opens or updates the pull request.
   Claude Code reviews `origin/main...HEAD` with read-only tools and posts its verdict in the
   thread, in Traditional Chinese.
5. **Merge on request.** When the owner replies `可以合併`, the bot merges `origin/main` into the
   branch. If Claude's latest review did not approve the PR, Claude posts a reminder first; the
   merge still goes ahead. Codex resolves any conflicts. The bot reruns the tests and merges the pull request.
   It leaves the worktree and branches in place; Claude backs up and removes them as
   described in [Cleanup after a merge](../AGENTS.md#cleanup-after-a-merge).

The bot reads every message the owner posts in the channel; a mention is optional. Replies in
a task thread go to that task:

| Message | Effect |
|---|---|
| any other text | Continue the task with this instruction. Starts a new review cycle. |
| `可以合併` | Sync `main`, test and merge the pull request. |
| `停止` | Stop the running agent. The branch and pull request are kept. |
| `繼續` | Resume a task interrupted by a restart, or a stopped task. |
| `任務：…` | Treated as an instruction for the open task; the bot says so. Merge or stop the task first to start a new one. |
| `討論 …` | Read-only planning answer from Codex, even inside a task thread. |
| `@Claude …` | Read-only answer from Claude, for example about code quality or a PR. Inside a task thread, `可以合併`, `停止` and `繼續` still act on the task. |

A thread can hold several tasks, one after another. Once its latest task is merged (from Slack or
on GitHub) or stopped, the thread is a discussion thread again, and a `任務：` reply starts a new
task with a new branch from the latest `main` and a new pull request. The bot checks the pull
request on GitHub before acting, so a PR merged outside Slack also frees the thread.

Any other message outside a task thread is a discussion: Codex answers read-only and changes
nothing. Its context is the thread's first message and latest 29 messages plus `AGENTS.md`, `ARCHITECTURE.md`,
`STATUS.md` and `DECISIONS.md` from the latest `origin/main`. To save a conclusion, say `記下來`:
Codex replies with the text to record, which the owner sends back as a `任務：` reply in the same
thread. Messages from other people, bots and edits are ignored,
as is everything outside the configured channel.

A discussion or task-thread reply that mentions the Claude app goes to Claude instead: Claude
Code answers with read-only tools (the reviewer's tool list) and the Claude app posts the answer.
The Codex app still receives the message, so the Claude app needs no Socket Mode or events; the
bot learns the Claude app's user ID from its bot token at start-up. Without that token, `@Claude`
messages are discussions with Codex.

Agents write GitHub Markdown, which Slack does not render. Every post is converted to Slack
mrkdwn first (`automation/scripts/slack_format.py`): headings and `**bold**` become `*bold*`,
bold next to Chinese text gets zero-width spaces so Slack renders it,
`-` items become `•`, Markdown links become Slack links and pipe tables become one bullet per
row. Code blocks, inline code and mentions are kept. The prompts also ask for Slack formatting.

Two Slack apps post in the channel. The **Codex** app receives the owner's messages and posts
development progress, pull requests and discussion answers; text Codex wrote is marked
`🛠 Codex：` inside the bot's fixed status text. The **Claude** app posts review verdicts,
merge readiness and merge reminders. It only posts, so it needs no Socket Mode or events. If its
token is not saved, or it cannot post (for example it is not in the channel), the Codex app posts
those messages instead, starting with `🔍 Claude：`. Every reply stays in the thread, so the channel shows one line per topic. A
question for the owner, a failure and a passed review mention the owner, so Slack notifies them.
If a thread's first message was deleted and a post fails, the bot logs it and keeps serving. Videos and figures a simulation produces, and those committed in a new pull request,
are uploaded to the task thread (up to six per step). Only one task runs at a time, because simulations share one GPU.

## Install on the server

Run these on the host as the user that owns the Codex and Claude Code logins, from the
workspace root.

1. **Create the Codex Slack app.** In your own workspace, create an app at api.slack.com/apps
   ("From scratch", for example named `Codex`), then:
   - **Socket Mode:** enable it and create an App-Level Token with `connections:write`
     (`xapp-...`).
   - **OAuth & Permissions, Bot Token Scopes:** `chat:write`, `files:write` (videos and
     figures), plus `groups:history` for a
     private channel or `channels:history` for a public one. Install the app to the workspace
     and copy the Bot User OAuth Token (`xoxb-...`). Reinstall after adding a scope.
   - **Event Subscriptions, Subscribe to bot events:** `message.groups` for a private channel,
     or `message.channels` for a public one.
   - **Channel:** create the task channel and invite the bot with `/invite @<bot name>`. The
     channel ID is at the bottom of the channel details. Your member ID is under your profile,
     More, Copy member ID.

   **Create the Claude Slack app** (optional) the same way, named for example `Claude`, with
   only the Bot Token Scopes `chat:write` and `files:write`; it needs no Socket Mode and no
   events. Install it, copy its Bot User OAuth Token and invite it to the channel.
2. **Save the secrets.**

   ```bash
   python3 -m automation.scripts.save_secrets
   ```

   It asks for the Codex app's two tokens, the two IDs and the Claude app's bot token (Enter
   skips it) without echoing them, checks their format and writes
   `~/.config/humanoid-agents/slack.json` with mode 600. The file never enters Git. To add or
   replace one value and keep the others, for example after creating the Claude app:

   ```bash
   python3 -m automation.scripts.save_secrets --only claude_bot_token
   ```

   Restart the service afterwards; its log line `Connected as ...; Claude app configured`
   confirms the token was read.
3. **Check the host.**

   ```bash
   python3 -m automation.scripts.check_install
   ```

   Success prints `Host is ready for the Slack agent service.`. Otherwise it lists each missing
   item, such as a secret, a CLI, or a missing `gh` login.
4. **Prepare the service.**

   ```bash
   bash automation/run_files/install_services.sh
   ```

   This creates a virtual environment in `~/.local/share/humanoid-agents/venv`. It checks out
   `origin/main` in the runtime worktree `~/Documents/.worktrees/agent-runtime` and installs the
   unit files from [systemd/](systemd/). It does not stop or start anything. Pass
   `--ref origin/<branch>` to run bot code that is not merged yet.
5. **Start.** This needs the owner's approval.

   ```bash
   bash automation/run_files/install_services.sh --enable
   sudo loginctl enable-linger "$USER"
   ```

   `--enable` enables and starts `humanoid-agents.service`. It leaves the earlier
   `cmu-slack-codex.service` running; stop that one separately with
   `systemctl --user disable --now cmu-slack-codex.service` when it is no longer needed.
   Linger keeps user services running after logout and starts them
   after a reboot. Add `--with-remote-control` to also start `claude remote-control` in the tmux
   session `claude-rc` after a reboot.

Follow the service with `journalctl --user -u humanoid-agents -f`. After merging changes to
this directory, run step 4 again and then `systemctl --user restart humanoid-agents`.
Task state lives in `~/.local/state/humanoid-agents/tasks.sqlite`. After a restart, the bot
posts in each interrupted thread.

## Tests

From the workspace root on the host:

```bash
python3 -m unittest discover -s automation/tests -q
```

Success prints `OK`. The tests use fake agents, a temporary SQLite file and a local bare Git
origin, so they need no Slack tokens or network access. `run_tests.sh` also runs them in the
container.

## Limits

- Codex and Claude Code use the logins of the account that runs the service, and their usage
  counts against those plans.
- The bot does not restart containers, move data, replace default checkpoints or start
  `sonic_tracker`. Tasks that need any of these stop and ask the owner.
- The bot runs its own code from the runtime worktree. Merged changes to `automation/` take
  effect only after step 3 and a restart.
