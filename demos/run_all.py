## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import subprocess
import sys
import time

from pathlib import Path

## personal
from huginn import manage_log

##
## === MAIN PROGRAM
##


def main():
    ## discover all demo scripts, which are every script here but this one
    demos_root = Path(__file__).parent
    demo_scripts = sorted(
        script_path for script_path in demos_root.rglob("*.py") if script_path.name != Path(__file__).name
    )
    if not demo_scripts:
        manage_log.log_outcome(
            "No demo scripts found.",
            status=manage_log.OutcomeStatus.SKIPPED,
        )
        sys.exit(0)
    ## run each script as a subprocess and collect results
    results: list[tuple[str, bool, float]] = []
    for script_path in demo_scripts:
        demo_label = str(
            script_path.relative_to(
                demos_root,
            ),
        )
        manage_log.log_task(
            f"Running {demo_label}",
            prepend_empty_line=True,
        )
        start_time = time.perf_counter()
        demo = subprocess.run(
            args=[sys.executable, str(script_path)],
            capture_output=True,
            text=True,
        )
        elapsed_time = time.perf_counter() - start_time
        demo_passed = demo.returncode == 0
        results.append((demo_label, demo_passed, elapsed_time))
        if demo_passed:
            manage_log.log_outcome(
                f"{demo_label} passed",
                status=manage_log.OutcomeStatus.SUCCESS,
                items={"elapsed": f"{elapsed_time:.2f}s"},
            )
        else:
            demo_output = (demo.stdout + demo.stderr).strip()
            if demo_output == "":
                demo_output = "(no demo output)"
            manage_log.log_outcome(
                f"{demo_label} failed",
                status=manage_log.OutcomeStatus.FAILURE,
                items={
                    "elapsed": f"{elapsed_time:.2f}s",
                    "demo_output": demo_output[:500],
                },
            )
    ## print summary and exit with non-zero code if any script failed
    num_demos_passed = sum(1 for (_, _demo_passed, _) in results if _demo_passed)
    total_demos = len(results)
    total_elapsed_time = sum(_elapsed_time for (_, _, _elapsed_time) in results)
    result_by_demo: dict[str, str] = {}
    for (demo_label, demo_passed, elapsed_time) in results:
        if demo_passed:
            result_by_demo[demo_label] = f"pass ({elapsed_time:.2f}s)"
        else:
            result_by_demo[demo_label] = f"FAIL ({elapsed_time:.2f}s)"
    manage_log.log_note(
        f"{num_demos_passed}/{total_demos} scripts passed in {total_elapsed_time:.2f}s.",
        items=result_by_demo,
        prepend_empty_line=True,
    )
    if num_demos_passed < total_demos:
        sys.exit(1)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
