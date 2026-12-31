## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import getpass

from pathlib import Path

## local
from jormi.ww_jobs import _submit_jobs

##
## === QUEUE
##


def load_queued_jobs() -> list[tuple[str, str]] | None:
    """Return the (id, name) pairs of the user's own jobs in the PBS queue; `None` if it can't be read."""
    queue_text = _submit_jobs.query_queue(cmd_parts=["qstat", "-f"])
    if queue_text is None:
        return None
    ## `qstat -f` lists the jobs of every user, so each job is matched on its owner, `<user>@<host>`
    user_name = getpass.getuser()
    queued_jobs: list[tuple[str, str]] = []
    for job_text in queue_text.split("Job Id:")[1:]:
        job_id_line, *attribute_lines = job_text.splitlines()
        attributes: dict[str, str] = {}
        for attribute_line in attribute_lines:
            attribute_name, _, attribute_value = attribute_line.strip().partition(" = ")
            attributes[attribute_name] = attribute_value
        owner_name = attributes.get("Job_Owner", "").split("@")[0]
        if (owner_name == user_name) and ("Job_Name" in attributes):
            job_id = job_id_line.strip().split(".")[0]
            queued_jobs.append((job_id, attributes["Job_Name"]))
    return queued_jobs


##
## === FUNCTIONS
##

_SCHEDULER = _submit_jobs.Scheduler(
    submit_program="qsub",
    directive_prefix="#PBS",
    short_name_option="-N",
    long_name_option=None,
    load_queued_jobs_fn=load_queued_jobs,
)


def load_job_tag_from_pbs_script(
    file_path: str | Path,
) -> str | None:
    """Return the job name set in the header of a PBS job script; `None` if the header does not set one."""
    return _submit_jobs.load_job_tag(
        file_path=file_path,
        scheduler=_SCHEDULER,
    )


def check_job_tag_in_queue(
    *,
    directory: str | Path,
    file_name: str,
) -> bool:
    """`True` iff one of the user's own queued PBS jobs has the name that is set in the job script."""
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
    """Submit a PBS job script via `qsub`; with `check_status`, skip a job that is already queued."""
    return _submit_jobs.submit_job(
        directory=directory,
        file_name=file_name,
        check_status=check_status,
        scheduler=_SCHEDULER,
    )


## } MODULE
