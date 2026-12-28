# Working in this repository

## Development workflow

1. **Discuss and inspect.** Read [STATUS.md](STATUS.md) first, and check [DECISIONS.md](DECISIONS.md) before proposing an approach (see [Project memory](#project-memory)). For a request to review, explain or propose a change, inspect the relevant code and tests first. Use [ARCHITECTURE.md](ARCHITECTURE.md) to identify the owning module and its public interfaces. If an existing experiment can answer the question, propose that run.
2. **Agree on scope.** State the goal, owning module, public interfaces involved and acceptance check. An explicit implementation request or the owner's approval of a proposal authorizes the agreed work through verification.
3. **Implement.** Start code changes on a task branch from the latest main. Use existing public APIs and follow the owning module's conventions. If new findings require a change of scope, explain the impact and resolve that decision with the owner. Make every code change in the source files themselves, including changes made only to run an experiment; never store it as a `.patch` or `.diff` file (see [Experiment code changes](#experiment-code-changes)).
4. **Verify.** Review the diff, run relevant tests and exercise the normal entry point. Match the evidence to the claim. For a renderer refactor, compare frames from identical input. For a behavior change, report the scenario, measured outcome and relevant video. State what remains unverified.
5. **Deliver.** Prepare one independently reviewable PR per code task. Include the result, verification evidence and any remaining limitations. The owner decides whether to merge. For an experiment with no code changes, deliver the results directly.

## Project memory

Chats and agents do not share conversations. They share these two files, so anything a later chat
needs must be written there.

- **[STATUS.md](STATUS.md)** is the current state: goal, what works, known gaps, work in progress and
  next steps. Rewrite outdated lines instead of appending, and keep it to one page.
- **[DECISIONS.md](DECISIONS.md)** is the reasons: decisions the owner made and approaches that did
  not work. Add a short dated entry with a link to the evidence. Mark a replaced entry as superseded
  instead of deleting it.
- **When to update.** Update them in the same PR when the work changes the status, settles a decision
  or rules out an approach. Leave them alone for other changes.
- **After a discussion without code changes.** When the owner says `記下來`, record the agreed
  conclusions in a small documentation-only PR. A read-only agent replies with the proposed text
  instead.
- **What to write.** Record only what the owner decided or the evidence shows. Mark open questions as
  open. The owner sets the current goal and next steps. Do not include secrets or private
  conversations.
- **If they disagree with the code or an experiment report,** trust the code or report and correct the
  file.

## Agent authority

Within the agreed scope, the agent can choose internal function boundaries and names, debug failures, add focused tests, run agreed checks and commit to the task branch. Carry prior authorization forward for the operation and scope it covers.

## Cleanup after a merge

Claude, as the PR reviewer, removes the task's worktree, local branch and GitHub branch after confirming on GitHub that the PR is merged, whether it was merged from Slack or elsewhere.

Developer agents do not delete their worktrees or branches, and do not clean up `data/` or `outputs/` folders, after a merge; they leave them for this step. When finishing a task, list in the PR description any uncommitted files in the worktree that are worth keeping, such as experiment outputs.

1. **Protect local files.** List the worktree's modified, untracked and gitignored files. Copy any that are not identical in the main checkout to a dated folder under `~/Documents/worktree-backups/`, outside every repository. Verify each copy byte for byte before removing anything.
2. **Remove.** Remove the worktree, delete the local branch with `git branch -d` and delete the GitHub branch.
3. **Keep when in doubt.** Keep the worktree and tell the owner if the PR is not merged, a process or container uses the folder, its Slack task is still open, the backup check fails or anything else is unclear.

This step never touches `main`, branches the owner created by hand, the Slack bot's runtime checkout or folders that belong to other repositories.

## When to propose a Skill

Propose a Skill for discussion when a workflow recurs and the owner repeatedly needs to explain how to choose the verification method, what evidence to collect, or what counts as success. Cite concrete past tasks and summarize the acceptance criteria that have become stable enough to reuse.

Keep fixed, repeatable steps in scripts and their module README. A Skill can guide the agent in choosing those steps and interpreting the results. The owner decides whether to create it; wait for that decision before implementation.

## Decisions reserved for the project owner

- **Research and behavior.** The owner sets the research question, desired robot behavior and acceptance criteria.
- **Architecture and contracts.** Agree on changes to module ownership or public contracts before implementation. Examples include required Motion Reference fields, coordinate frames, units and Dataset Contract revisions.
- **Data and equipment.** Obtain explicit scope for moving or overwriting data, replacing a default checkpoint, restarting an in-use container or initiating physical robot motion.
- **Release decisions.** The owner decides when to merge, promote an experimental model, tag a Foundation release or retire a workflow that is still in use.

## Documentation maintenance

Update the document whose answer changes, in the same change as the code or experiment.

- **Module README.** Update it when a command, prerequisite, input, output or verification step changes. Give a runnable example, say where to run it and describe what success looks like.
- **Design document.** Update it when an implementation decision or reproduction requirement changes. Record the reason and the settings or dependencies needed to reproduce the behavior.
- **Experiment results.** Update the report when new evidence changes a conclusion, a known limitation or the choice of checkpoint. Identify the versions compared, test conditions, number of runs, metrics and failure cases. Link to the supporting artifacts and preserve the context of earlier results.
- **Third-party dependencies.** Follow [the dependency register](third_party/README.md) for additions, upgrades and removals. Update it in the same PR. Keep revision pins in Git and avoid separate dependency metadata JSON files.
- **STATUS.md and DECISIONS.md.** Follow [Project memory](#project-memory).
- **ARCHITECTURE.md.** Update the public interface index and relevant data flow when module ownership, a cross-module API, a shared contract or a dependency between modules changes. Link to the contract or implementation for field-level details.
- **AGENTS.md.** Update it when the project owner confirms a change to the development workflow, decision authority or project preferences.

## Project owner preferences

- **Source and tests.** Put first-party Python programs and helpers in the owning component's `scripts/` directory. Shared helpers without module knowledge go in `common/scripts/`. Keep tests in `tests/` and package markers in their packages.
- **Runnable tools.** Put Bash entry points in the owning component's `run_files/`. For a user-facing tool, document a directly runnable command such as `bash evaluation/run_files/evaluate.sh --scenario turn_in_place`. In the module README, state the working directory and whether the command runs on the host or inside the SONIC container. Use a workspace-level `run_files/` for tools shared across the whole project.
- **Configuration.** Put user-editable module defaults in the owning component's `config/config.yaml`. Keep dataset manifests, contracts and trial artifacts in their established formats.
- **Readability.** Use descriptive names, four-space Python indentation and one statement per line. Separate setup, action and assertions in tests. Split dense control flow into steps a reader can follow.
- **Communication.** Lead with the conclusion. Default to a short reply, usually three to six points. When asked for a code walkthrough, start at the actual entry point and trace the calls in execution order.

## Experiment code changes

An experiment that needs different code must change the code in the same PR, so the change is reviewed, tested and reproducible from main.

- Edit the owning module's source, behind a setting or an explicit argument when the default behavior must stay unchanged. Add or update its tests.
- Never commit `runtime.patch`, `*.patch` or `*.diff` files, and never ask a reader to apply one before running an experiment. A change to another module's code follows that module's public interface and conventions, as any other change does.
- A change to `third_party/` sources is out of scope for an experiment PR. Propose it to the owner first.
- Store experiment videos and NPZ evidence only on the simulation server under `~/Documents/humanoid_experiment_evidence/<experiment_name>/`. Keep the settings, text summaries, metrics and server paths in Git. The experiment README must name the source commit and reproduction command.
- If an experiment needs code that is not merged yet, base the PR on that PR's branch and say so, rather than copying the change.

Earlier experiment patches were moved into the source; the original files remain in Git history. The remaining `approach_cached_heading_v1/sonic.patch` predates this rule and changes the third-party SONIC vendor tree.

## Workspace development conventions

- Use regular package imports and run CLI modules with `python3 -m ...` from the
  workspace root. Do not use importlib file loaders, sys.path manipulation, or
  function __globals__ to reach shared helpers.
- Put helpers that several modules need, and that carry no module knowledge, in
  [common/](common/README.md): the workspace root, YAML settings, JSON files and the
  SONIC interpreter switch. Reuse them instead of writing a module-local copy or
  importing a helper from another module. `common` imports no workspace module;
  module-specific knowledge such as joint orders, dataset layouts or DDS settings
  stays in its owning module and is reached through that module's public interface.
- Data Collection and Motion Models do not import each other. Motion Models reads
  Data Collection output only through the Dataset Contract files. A capture that
  runs a model goes through Evaluation, which passes the model to Data Collection
  as a hook (see `evaluation/run_files/collect_with_model.sh`).
  `data_collection/tests/test_module_boundary.py` enforces the import rule.
- Import another module only through the public interfaces and dependencies listed in
  [ARCHITECTURE.md](ARCHITECTURE.md). No module imports Evaluation, and Execution
  Backend imports no workspace module other than `common`. Agree on a new cross-module dependency
  with the owner and record it in ARCHITECTURE.md in the same PR.
- Do not add paths into the old `socialnav_humanoid_ws` workspace. Resolve inputs from
  this workspace; mention the old workspace only in provenance records such as dataset
  metadata and migration notes.
- Keep user-facing Docker entry scripts under docker/run_files/ and shared image profiles
  in docker/config/config.yaml. Reuse the existing container management code.
  Execution Backend owns simulation and DDS settings. Robot Control owns SONIC
  configuration, reference adaptation and the manual controller terminal.
- Reuse existing images and the third_party checkout. Preserve the native SONIC
  Init Done / ] / CONTROL / Enter workflow; do not automate operator keys.
- Preserve data and provenance. Formatting/refactoring does not authorize data
  migration, controller startup, container restart, simulation or physical motion.
- Keep third-party sources and unrelated user changes outside routine refactors.
- Read and write JSON with `read_json` and `write_json` from
  `common.scripts.json_files`, not `json.loads(path.read_text())` or a local writer.
  Line-oriented formats such as `.jsonl` may still use `json.dumps` per record.
- Keep `run_files/*.sh` to argument handling, environment setup and calls to
  `python3 -m <module>.scripts.<name>`. Logic beyond a one-line expression, such as
  checking whether a trial is complete, belongs in the owning module's `scripts/`
  with tests, not in an inline `python3 - <<EOF` heredoc or `python3 -c` block.
- Add tests for every new `scripts/*.py` file in the same PR. Cover the public
  functions, the output format and the rejection of invalid input, using small
  synthetic inputs that run offline in the SONIC container without recorded data.
- Keep generic settings and switches generic. A setting such as
  `demonstration_reference` must not accept only one skill. Write the generic checks
  once and dispatch skill-specific requirements by skill name, so another skill can
  reuse the switch without editing the generic path.
