## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import shlex
import subprocess

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

## personal (remote)
from huginn import manage_log, manage_shell

##
## === SCHEDULER
##


@dataclass(frozen=True)
class Scheduler:
    """
    What differs between job schedulers when a job is submitted.

    Fields
    ---
    - `submit_program`:
        Program that submits a job script, e.g. `qsub`.

    - `directive_prefix`:
        Word that starts each header line the scheduler reads, e.g. `#PBS`.

    - `short_name_option`:
        Option that names the job, whose value may be attached to it, e.g. `-N`.

    - `long_name_option`:
        Long form of the same option, e.g. `--job-name`; `None` if there is none.

    - `load_queued_jobs_fn`:
        Returns the (id, name) pairs of the user's own queued jobs, or `None` if the queue can't be read.
    """

    submit_program: str
    directive_prefix: str
    short_name_option: str
    long_name_option: str | None
    load_queued_jobs_fn: Callable[[], list[tuple[str, str]] | None]


##
## === JOB NAME
##


def _get_job_tag_from_options(
    *,
    options: list[str],
    scheduler: Scheduler,
) -> str | None:
    for option_index, option in enumerate(options):
        if option in (scheduler.short_name_option, scheduler.long_name_option):
            following_options = options[option_index + 1:]
            if len(following_options) > 0:
                return following_options[0]
            else:
                return None
        elif (scheduler.long_name_option is not None) and option.startswith(f"{scheduler.long_name_option}="):
            return option.removeprefix(f"{scheduler.long_name_option}=") or None
        elif option.startswith(scheduler.short_name_option):
            return option.removeprefix(scheduler.short_name_option)
    return None


def load_job_tag(
    *,
    file_path: str | Path,
    scheduler: Scheduler,
) -> str | None:
    """
    Return the job name set in the header of a job script; `None` if the header does not set one.

    Like the schedulers, this reads only the directives above the first command, and skips commented-out ones.
    """
    script_text = Path(file_path).read_text(encoding="utf-8")
    for line in script_text.splitlines():
        words = line.split(maxsplit=1)
        if len(words) == 0:
            continue
        if not words[0].startswith("#"):
            return None
        if (words[0] == scheduler.directive_prefix) and (len(words) == 2):
            job_tag = _get_job_tag_from_options(
                options=shlex.split(words[1], comments=True),
                scheduler=scheduler,
            )
            if job_tag is not None:
                return job_tag
    return None


##
## === SUBMIT
##


def check_job_tag_in_queue(
    *,
    directory: str | Path,
    file_name: str,
    scheduler: Scheduler,
) -> bool:
    """`True` iff one of the user's own queued jobs has the name that is set in the job script."""
    file_path = Path(directory) / file_name
    if not file_path.is_file():
        manage_log.log_outcome(
            f"`{file_name}` job file does not exist in: {directory}",
            status=manage_log.OutcomeStatus.WARNING,
        )
        return False
    job_tag = load_job_tag(
        file_path=file_path,
        scheduler=scheduler,
    )
    if job_tag is None:
        manage_log.log_outcome(
            f"`{scheduler.directive_prefix}` job name not found in job file: {file_name}",
            status=manage_log.OutcomeStatus.WARNING,
        )
        return False
    queued_jobs = scheduler.load_queued_jobs_fn()
    if queued_jobs is None:
        return False
    return any(_queued_job_tag == job_tag for _, _queued_job_tag in queued_jobs)


def submit_job(
    *,
    directory: str | Path,
    file_name: str,
    check_status: bool,
    scheduler: Scheduler,
) -> bool:
    """Submit a job script; `True` iff it was submitted. With `check_status`, skip a job that is already queued."""
    directory = Path(directory).resolve()
    if check_status and check_job_tag_in_queue(
            directory=directory,
            file_name=file_name,
            scheduler=scheduler,
    ):
        manage_log.log_outcome(
            f"Job is already in the queue: {file_name}",
            status=manage_log.OutcomeStatus.SKIPPED,
        )
        return False
    manage_log.log_task(f"Submitting job: {file_name}")
    try:
        manage_shell.run_cmd_and_show_output(
            cmd_parts=[scheduler.submit_program, file_name],
            working_directory=directory,
            timeout_seconds=60,
        )
        return True
    except (subprocess.SubprocessError, FileNotFoundError) as error:
        manage_log.log_outcome(
            f"Failed to submit job `{file_name}`: {error}",
            status=manage_log.OutcomeStatus.FAILURE,
        )
        return False


##
## === QUEUE
##


def query_queue(
    *,
    cmd_parts: list[str],
) -> str | None:
    """Return what a queue command prints; log the failure and return `None` if the queue can't be read."""
    try:
        return manage_shell.query_cmd_and_capture_output(
            cmd_parts=cmd_parts,
            timeout_seconds=60,
        )
    except (subprocess.SubprocessError, FileNotFoundError) as error:
        manage_log.log_outcome(
            f"Error retrieving job info from the queue: {error}",
            status=manage_log.OutcomeStatus.FAILURE,
        )
        return None


## } MODULE
