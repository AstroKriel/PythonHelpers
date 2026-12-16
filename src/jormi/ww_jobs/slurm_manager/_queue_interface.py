## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import subprocess
from pathlib import Path

## personal (remote)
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
    """Submit a SLURM job script via `sbatch`."""
    directory = Path(directory).resolve()
    if check_status and check_job_tag_in_queue(
            directory=directory,
            file_name=file_name,
    ):
        manage_log.log_outcome(
            f"Job is already running: {file_name}",
            status=manage_log.OutcomeStatus.SKIPPED,
        )
        return False
    manage_log.log_task(f"Submitting job: {file_name}")
    try:
        manage_shell.run_cmd_and_show_output(
            cmd_parts=["sbatch", file_name],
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
    """Check if a job with the same name is already in the SLURM queue."""
    file_path = Path(directory) / file_name
    if not file_path.is_file():
        manage_log.log_outcome(
            f"`{file_name}` job file does not exist in: {directory}",
            status=manage_log.OutcomeStatus.WARNING,
        )
        return False
    job_tag = load_job_tag_from_slurm_script(file_path=file_path)
    if not job_tag:
        manage_log.log_outcome(
            f"`#SBATCH --job-name` not found in job file: {file_name}",
            status=manage_log.OutcomeStatus.WARNING,
        )
        return False
    queued_jobs = load_queued_jobs()
    if not queued_jobs:
        return False
    queued_job_tags = [tag for _, tag in queued_jobs]
    return job_tag in queued_job_tags


def load_job_tag_from_slurm_script(
    *,
    file_path: str | Path,
) -> str | None:
    """Extract the job name from a SLURM job script."""
    file_path = Path(file_path)
    with file_path.open("r", encoding="utf-8") as file_pointer:
        for line in file_pointer:
            line_content = line.strip()
            if line_content.startswith("#SBATCH --job-name="):
                return line_content.split("=", 1)[-1]
    return None


def load_queued_jobs() -> list[tuple[str, str]] | None:
    """Collect all (job_id, job_name) pairs currently in the SLURM queue."""
    try:
        queue_text = manage_shell.query_cmd_and_capture_output(
            cmd_parts=["squeue", "--me", "--format=%i,%j", "--noheader"],
            timeout_seconds=60,
        )
        if not queue_text:
            return []
        else:
            jobs: list[tuple[str, str]] = []
            for line in queue_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",", 1)
                if len(parts) == 2:
                    jobs.append((parts[0], parts[1]))
            return jobs
    except (subprocess.SubprocessError, FileNotFoundError) as error:
        manage_log.log_outcome(
            f"Error retrieving job info from the queue: {error}",
            status=manage_log.OutcomeStatus.FAILURE,
        )
        return None


## } MODULE
