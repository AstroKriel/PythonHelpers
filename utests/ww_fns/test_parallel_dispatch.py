## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import os
import shutil
import time
import traceback
import unittest

from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import numpy

## personal (remote)
from saga import annotate_panel, manage_figure

## local
from jormi.ww_fns import parallel_dispatch
from jormi.ww_io import manage_io

##
## === WORKER FUNCTIONS
##


@dataclass(frozen=True)
class PlotTaskResult:
    success: bool
    pid: int | None
    mpl_cache_dir: str | None
    tex_output_dir: str | None


def dummy_task(
    arg: Any,
) -> Any:
    return arg


def cpu_heavy_task(
    block_of_values: list[float],
) -> float:
    total = 0.0
    for _ in range(500):
        for value in block_of_values:
            total += math.sin(
                math.log(
                    abs(value) + 1.0,
                ),
            )
    return total


def sleepy_task(
    duration: float,
) -> None:
    time.sleep(duration)


def error_task() -> None:
    raise ValueError("Simulated error")


def chained_error_task(
    value: int,
) -> None:
    try:
        raise ValueError(f"density is zero in {value} cells.")
    except ValueError as error:
        raise ValueError(f"cannot compute velocity for task {value}.\nrerun the simulation.") from error


def mixed_task(
    value: float,
) -> float:
    return value / (value - 5)


def crashing_task() -> None:
    os._exit(1)


def delayed_return(
    *,
    duration: float,
    result: Any,
) -> Any:
    time.sleep(duration)
    return result


def plot_task(
    *,
    fig_directory: Path,
    num_samples: int,
) -> PlotTaskResult:
    try:
        figure, panel = manage_figure.create_figure()
        x_values = numpy.linspace(0, 5 * numpy.pi, num_samples)
        y_values = numpy.sin(x_values)
        panel.plot(
            x_values,
            y_values,
            color="black",
            ls="-",
            lw=1,
            marker="o",
            ms=5,
        )
        panel.set_xlabel(r"$\sum_{\forall i}x_{i}^{2}$")
        panel.set_ylabel(r"$\sin(2\pi x + 32)$")
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.05,
            y_pos_fraction=0.95,
            label=r"$(0.05, 0.95)$ \% of the figure uniform_domain",
        )
        fig_name = f"plot_with_{(num_samples):04d}_samples.png"
        figure_path = fig_directory / fig_name
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
            verbose=False,
        )
        return PlotTaskResult(
            success=True,
            pid=os.getpid(),
            mpl_cache_dir=os.environ.get("MPLCONFIGDIR"),
            tex_output_dir=os.environ.get("TEXMFOUTPUT"),
        )
    except Exception:
        return PlotTaskResult(
            success=False,
            pid=None,
            mpl_cache_dir=None,
            tex_output_dir=None,
        )


class Tests(unittest.TestCase):

    def test_parallel_plotting(
        self,
    ):
        script_directory = Path(__file__).parent
        fig_directory = script_directory / "plots"
        manage_io.create_directory(fig_directory, verbose=False)
        self.addCleanup(shutil.rmtree, fig_directory, True)
        grouped_args = [
            {
                "fig_directory": fig_directory,
                "num_samples": 10,
            },
            {
                "fig_directory": fig_directory,
                "num_samples": 20,
            },
            {
                "fig_directory": fig_directory,
                "num_samples": 30,
            },
            {
                "fig_directory": fig_directory,
                "num_samples": 40,
            },
        ]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=plot_task,
            grouped_args=grouped_args,
            show_progress=False,
            enable_plotting=True,
            num_workers=2,
        )
        self.assertEqual(
            all(result.success for result in results),
            True,
        )
        self.assertTrue(
            all(result.pid is not None for result in results),
        )
        cache_dirs_by_pid = {result.pid: (result.mpl_cache_dir, result.tex_output_dir) for result in results}
        self.assertEqual(
            len(cache_dirs_by_pid),
            2,
        )
        self.assertEqual(
            len(
                set(
                    cache_dirs_by_pid.values(),
                ),
            ),
            2,
        )

    def test_timeout(
        self,
    ):
        grouped_args = [(duration, ) for duration in [0.5, 1, 3, 5]]
        try:
            parallel_dispatch.run_in_parallel(
                worker_fn=sleepy_task,
                grouped_args=grouped_args,
                timeout_seconds=1.5,
                num_workers=2,
                show_progress=False,
            )
            self.fail("Expected a RuntimeError due to timeout, but none was raised.")
        except RuntimeError as runtime_error:
            self.assertIn(
                "tasks failed",
                str(runtime_error),
            )
            self.assertNotIn(
                "Task 0 timed out",
                str(runtime_error),
            )
            self.assertNotIn(
                "Task 1 timed out",
                str(runtime_error),
            )
            self.assertIn(
                "Task 2 timed out",
                str(runtime_error),
            )
            self.assertIn(
                "Task 3 timed out",
                str(runtime_error),
            )
            self.assertNotIn(
                "Task 4 timed out",
                str(runtime_error),
            )

    def test_parallel_correctness(
        self,
    ):
        num_values_per_block = 10
        num_blocks = 6
        blocks = [[float(value) for value in range(num_values_per_block)] for _ in range(num_blocks)]
        grouped_args = [(block_of_values, ) for block_of_values in blocks]
        expected_results = [cpu_heavy_task(block_of_values) for block_of_values in blocks]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=cpu_heavy_task,
            grouped_args=grouped_args,
            num_workers=2,
            show_progress=False,
        )
        self.assertEqual(
            len(results),
            len(expected_results),
        )
        for result, expected in zip(results, expected_results):
            self.assertEqual(
                result,
                expected,
            )

    def test_empty_grouped_args(
        self,
    ):
        grouped_args = []
        result = parallel_dispatch.run_in_parallel(
            worker_fn=dummy_task,
            grouped_args=grouped_args,
            num_workers=2,
            show_progress=False,
        )
        self.assertEqual(
            result,
            [],
        )

    def test_exception_propagation(
        self,
    ):
        grouped_args = [()] * 3
        with self.assertRaises(RuntimeError) as cm:
            parallel_dispatch.run_in_parallel(
                worker_fn=error_task,
                grouped_args=grouped_args,
                num_workers=2,
                show_progress=False,
            )
        error_lines = str(cm.exception).split("\n")[1:]
        self.assertEqual(
            len(error_lines),
            3,
        )
        self.assertTrue(
            all("ValueError" in line for line in error_lines),
        )

    def test_mixed_success_failure(
        self,
    ):
        grouped_args = [(task_index, ) for task_index in range(10)]
        with self.assertRaises(RuntimeError) as cm:
            parallel_dispatch.run_in_parallel(
                worker_fn=mixed_task,
                grouped_args=grouped_args,
                num_workers=2,
                show_progress=False,
            )
        error = cm.exception
        self.assertIn(
            "Task 5 failed",
            str(error),
        )
        self.assertIn(
            "Task 5 failed: ZeroDivisionError",
            str(error),
        )

    def test_process_expiry_handling(
        self,
    ):
        grouped_args = [()] * 3
        with self.assertRaises(RuntimeError) as cm:
            parallel_dispatch.run_in_parallel(
                worker_fn=crashing_task,
                grouped_args=grouped_args,
                num_workers=2,
                show_progress=False,
            )
        self.assertIn(
            "ProcessExpired",
            str(cm.exception),
        )

    def test_result_ordering(
        self,
    ):
        grouped_args = [
            {
                "duration": 0.2,
                "result": 3,
            },
            {
                "duration": 10.1,
                "result": 1,
            },
            {
                "duration": 0.3,
                "result": 4,
            },
            {
                "duration": 0.0,
                "result": 2,
            },
        ]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=delayed_return,
            grouped_args=grouped_args,
            num_workers=4,
            show_progress=False,
        )
        self.assertEqual(
            results,
            [3, 1, 4, 2],
        )

    def test_failures_keep_the_full_message_and_the_errors_below_it(
        self,
    ):
        with self.assertRaises(RuntimeError) as context:
            parallel_dispatch.run_in_parallel(
                worker_fn=chained_error_task,
                grouped_args=[7, 8],
                num_workers=2,
                show_progress=False,
            )
        for value in (7, 8):
            self.assertIn(
                f"cannot compute velocity for task {value}.\n    rerun the simulation.",
                str(context.exception),
            )
        printed_error = "".join(traceback.format_exception(context.exception))
        self.assertIn(
            "density is zero in 7 cells.",
            printed_error,
        )

    def test_various_data_types(
        self,
    ):
        grouped_args = [
            ("hello", ),
            ({
                "key": "value",
            }, ),
            (123, ),
            (b"bytes", ),
        ]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=dummy_task,
            grouped_args=grouped_args,
            num_workers=2,
            show_progress=False,
        )
        expected_results = [args[0] for args in grouped_args]
        self.assertEqual(
            results,
            expected_results,
        )

    def test_scalar_arg_normalisation(
        self,
    ):
        ## scalar args (non-list, non-tuple) should be wrapped into single-element lists
        grouped_args = [1, 2, 3]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=dummy_task,
            grouped_args=grouped_args,
            num_workers=2,
            show_progress=False,
        )
        self.assertEqual(
            results,
            [1, 2, 3],
        )

    def test_show_progress_does_not_crash(
        self,
    ):
        ## show_progress=True wraps iteration in tqdm; verify it doesn't alter results
        grouped_args = [(task_index, ) for task_index in range(4)]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=dummy_task,
            grouped_args=grouped_args,
            num_workers=2,
            show_progress=True,
        )
        self.assertEqual(
            results,
            [0, 1, 2, 3],
        )

    def test_default_num_workers(
        self,
    ):
        ## num_workers=None should fall back to os.cpu_count() without error
        grouped_args = [(task_index, ) for task_index in range(4)]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=dummy_task,
            grouped_args=grouped_args,
            num_workers=None,
            show_progress=False,
        )
        self.assertEqual(
            results,
            [0, 1, 2, 3],
        )

    def test_no_timeout(
        self,
    ):
        ## timeout_seconds=None should not raise for tasks that take some time
        grouped_args = [
            {
                "duration": 0.1,
                "result": 2,
            },
            {
                "duration": 0.1,
                "result": 3,
            },
        ]
        results = parallel_dispatch.run_in_parallel(
            worker_fn=delayed_return,
            grouped_args=grouped_args,
            timeout_seconds=None,
            num_workers=2,
            show_progress=False,
        )
        self.assertEqual(
            results,
            [2, 3],
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
