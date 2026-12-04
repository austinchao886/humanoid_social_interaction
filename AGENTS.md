# Workspace development conventions

- Use readable Python: four-space indentation, one statement per line, descriptive
  names, and separated setup/action/assertion sections in tests. Do not compress
  workflows into semicolon chains or nested conditional expressions.
- Place first-party Python programs and helper modules in the owning component's
  `scripts/` directory. Keep tests in `tests/` and package markers in their packages.
- Place shell scripts in the owning component's `run_files/` directory. Use the
  workspace-level `run_files/` for tools that apply to the whole project.
- Keep user-editable module defaults in `config/config.yaml` under the module or
  component that owns them.
- Use regular package imports and run CLI modules with `python3 -m ...` from the
  workspace root. Do not use importlib file loaders, sys.path manipulation, or
  function __globals__ to reach shared helpers.
- Keep user-facing Docker entry scripts under docker/run_files/ and shared image profiles
  in docker/config/config.yaml. Reuse the existing container management code.
  Execution Backend owns simulation and DDS settings. Robot Control owns SONIC
  configuration, reference adaptation and the manual controller terminal.
- Reuse existing images and the third_party checkout. Preserve the native SONIC
  Init Done / ] / CONTROL / Enter workflow; do not automate operator keys.
- Preserve data and provenance. Formatting/refactoring does not authorize data
  migration, controller startup, container restart, simulation or physical motion.
- Keep third-party sources and unrelated user changes outside routine refactors.
