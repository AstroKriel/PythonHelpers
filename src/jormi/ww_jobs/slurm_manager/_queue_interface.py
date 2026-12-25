## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## local
from jormi.ww_jobs import _submit_jobs

##
## === QUEUE
##


def load_queued_jobs() -> list[tuple[str, str]] | None:
    """Return the (id, name) pairs of the user's own jobs in the SLURM queue; `None` if it can't be read."""
    queue_text = _submit_jobs.query_queue(cmd_parts=["squeue", "--me", "--format=%i,%j", "--noheader"])
    if queue_text is None:
        return None
    queued_jobs: list[tuple[str, str]] = []
    for line in queue_text.splitlines():
        job_id, separator, job_tag = line.strip().partition(",")
        if separator != "":
            queued_jobs.append((job_id, job_tag))
    return queued_jobs


##
## === FUNCTIONS
##

_SCHEDULER = _submit_jobs.Scheduler(
    submit_program="sbatch",
    directive_prefix="#SBATCH",
    short_name_option="-J",
    long_name_option="--job-name",
    load_queued_jobs_fn=load_queued_jobs,
)


def load_job_tag_from_slurm_script(
    *,
    file_path: str | Path,
) -> str | None:
    """Return the job name set in the header of a SLURM job script; `None` if the header does not set one."""
    return _submit_jobs.load_job_tag(
        file_path=file_path,
        scheduler=_SCHEDULER,
    )


def check_job_tag_in_queue(
    *,
    directory: str | Path,
    file_name: str,
) -> bool:
    """`True` iff one of the user's own queued SLURM jobs has the name that is set in the job script."""
    return _submit_jobs.check_job_tag_in_queue(
        directory=directory,
        file_name=file_name,
        scheduler=_SCHEDULER,
    )


def submit_job(
    *,
    directory: str | Path,
    file_name: str,
    check_status: bool = False,
) -> bool:
    """Submit a SLURM job script via `sbatch`; with `check_status`, skip a job that is already queued."""
    return _submit_jobs.submit_job(
        directory=directory,
        file_name=file_name,
        check_status=check_status,
        scheduler=_SCHEDULER,
    )


## } MODULE
