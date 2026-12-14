## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import subprocess
from pathlib import Path

## personal
from huginn import manage_log, manage_shell

##
## === FUNCTIONS
##


def submit_job(
    *,
    directory: str | Path,
    file_name: str,
    check_status: bool = False,
) -> bool:
    directory = Path(directory).resolve()
    if check_status and check_job_tag_in_queue(
            directory=directory,
            file_name=file_name,
    ):
        manage_log.log_outcome(
            f"Job is already currently running: {file_name}",
            status=manage_log.OutcomeStatus.SKIPPED,
        )
        return False
    manage_log.log_task(f"Submitting job: {file_name}")
    try:
        manage_shell.run_cmd_and_show_output(
            cmd_parts=["qsub", file_name],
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


def check_job_tag_in_queue(
    *,
    directory: str | Path,
    file_name: str,
) -> bool:
    """Checks if a job name is already in the queue."""
    file_path = Path(directory) / file_name
    if not file_path.is_file():
        manage_log.log_outcome(
            f"`{file_name}` job file does not exist in: {directory}",
            status=manage_log.OutcomeStatus.WARNING,
        )
        return False
    job_tag = load_job_tag_from_pbs_script(file_path)
    if not job_tag:
        manage_log.log_outcome(
            f"`#PBS -N` not found in job file: {file_name}",
            status=manage_log.OutcomeStatus.WARNING,
        )
        return False
    queued_jobs = load_queued_jobs()
    if not queued_jobs:
        return False
    queued_job_tags = [job_tag for _, job_tag in queued_jobs]
    return job_tag in queued_job_tags


def load_job_tag_from_pbs_script(
    file_path: str | Path,
) -> str | None:
    """Gets the job name from a PBS job script."""
    file_path = Path(file_path)
    with file_path.open("r", encoding="utf-8") as file_pointer:
        for line in file_pointer:
            if "#PBS -N" in line:
                segments = line.strip().split()
                if len(segments) < 3:
                    return None
                return segments[-1]
    return None


def load_queued_jobs() -> list[tuple[str, str]] | None:
    """Collects all job (id, name) pairs currently in the queue."""
    try:
        queue_text = manage_shell.query_cmd_and_capture_output(
            cmd_parts=["qstat", "-f"],
            timeout_seconds=60,
        )
        if not queue_text:
            return []
        else:
            jobs: list[tuple[str, str]] = []
            job_id: str | None = None
            job_tag: str | None = None
            for line in queue_text.splitlines():
                stripped = line.strip()
                if stripped.startswith("Job Id:"):
                    if job_id and job_tag:
                        jobs.append((job_id, job_tag))
                    job_id = stripped.split("Job Id:")[-1].strip().split(".")[0]
                    job_tag = None  # reset
                elif "Job_Name =" in stripped:
                    job_tag = stripped.split("Job_Name =")[-1].strip()
            if job_id and job_tag:
                jobs.append((job_id, job_tag))
            return jobs if jobs else []
    except (subprocess.SubprocessError, FileNotFoundError) as error:
        manage_log.log_outcome(
            f"Error retrieving job info from the queue: {error}",
            status=manage_log.OutcomeStatus.FAILURE,
        )
        return None


## } MODULE
