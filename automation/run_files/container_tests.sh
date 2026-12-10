#!/usr/bin/env bash
# Inside the SONIC container: run each module's tests, then import every scripts/*.py module.
# Called by run_tests.sh; prints one "<module>: ran=N rc=R" line per suite and exits 1 on failure.
python_bin=/opt/sonic-teleop/bin/python3
failed=0
suites=(common/tests robot_control/tests data_collection/tests evaluation/tests motion_models/tests
        execution_backend/sim/tests automation/tests)
for suite in "${suites[@]}"; do
    [[ -d "$suite" ]] || continue
    output="$("$python_bin" -m unittest discover -s "$suite" -q 2>&1)" && status=0 || status=$?
    count="$(grep -oE '^Ran [0-9]+' <<<"$output" | grep -oE '[0-9]+' || true)"
    echo "${suite%%/*}: ran=${count:-0} rc=$status"
    if (( status != 0 )); then
        failed=1
        grep -E '^(ERROR|FAIL):|Error:|error:' <<<"$output" | head -15 || true
    fi
done
modules=$(find common data_collection evaluation motion_models robot_control execution_backend automation \
    -path '*/scripts/*.py' -not -name '__init__.py' | sort)
for file in $modules; do
    module="${file%.py}"
    module="${module//\//.}"
    if ! error="$("$python_bin" -c "import $module" 2>&1 >/dev/null)"; then
        echo "IMPORT FAIL $module: $(tail -1 <<<"$error")"
        failed=1
    fi
done
exit $failed
