# Common

Small helpers that every workspace module may import. `common` imports no workspace module, so using it never ties one module to another.

## What it provides

| Helper | Import | Use it to |
|---|---|---|
| Workspace root | `from common.scripts.workspace import WORKSPACE_ROOT` | Build paths from the workspace root instead of counting `Path(__file__).parents[...]`. |
| YAML settings | `from common.scripts.config import read_yaml_config` | Read a YAML mapping. Invalid YAML or a non-mapping raises `ValueError` naming the file. |
| JSON files | `from common.scripts.json_files import read_json, write_json` | Read JSON (`reject_nonfinite=True` refuses NaN and Infinity). Write JSON without NaN or Infinity; `atomic=True` renames a complete temporary file over the target so a concurrent reader never sees a partial file; `indent=2` writes readable files with a trailing newline. |
| SONIC interpreter | `from common.scripts.sonic_python import use_sonic_python` | At the top of a CLI that needs the SONIC virtual environment, call `use_sonic_python("package.module")` before importing MuJoCo or Torch. Inside the container it restarts the command with the interpreter named in `docker/config/config.yaml`; on the host it does nothing. |

## Rules for adding a helper

- Add a helper here only when two or more modules need the same behavior and it carries no module knowledge. Reading a file format qualifies. Joint orders, dataset layouts, DDS settings and SONIC protocols do not: they belong to the module that owns them and are reached through its public interface in [ARCHITECTURE.md](../ARCHITECTURE.md).
- Import only the standard library and packages present in both the SONIC image and the training image (currently `yaml`). Never import `data_collection`, `motion_models`, `teleoperation`, `robot_control`, `execution_backend` or `evaluation`. `common/tests/test_common.py` fails if you do.
- Before writing a new file, path or YAML helper in a module, check this table and reuse the helper here.
- Callers read and write JSON through `read_json` and `write_json` rather than `json.loads(path.read_text())`; see the workspace conventions in [AGENTS.md](../AGENTS.md#workspace-development-conventions).
- Changing a helper's behavior changes every caller. Search for its imports and run every module's tests.
- Data Collection has its own internal `data_collection/scripts/common/` package. It is unrelated to this workspace-level `common`.

## Verify

From the workspace root, on the host or inside the SONIC container:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s common/tests -q
```

Success prints `OK`. The tests cover the readers and writers and check that `common` imports no workspace module.
