## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import types
import unittest
import unittest.mock

## personal
from huginn import manage_shell

## local
from jormi.ww_jobs import pbs_manager, slurm_manager

##
## === HELPERS
##

_USER_NAME = "me"


def _make_pbs_queue_text(
    *,
    owner_name: str,
    job_tag: str,
) -> str:
    return f"Job Id: 12.server\n    Job_Name = {job_tag}\n    Job_Owner = {owner_name}@host\n    job_state = R\n"


def _submit_with_queue(
    *,
    job_manager: types.ModuleType,
    header_line: str,
    queue_text: str,
) -> bool:
    """Submit a job script, with `queue_text` in place of what the scheduler prints; `True` iff it was submitted."""
    with (
            tempfile.TemporaryDirectory() as directory_name,
            unittest.mock.patch("getpass.getuser", return_value=_USER_NAME),
            unittest.mock.patch.object(manage_shell, "query_cmd_and_capture_output", return_value=queue_text),
            unittest.mock.patch.object(manage_shell, "run_cmd_and_show_output") as submit_cmd,
    ):
        script_path = pathlib.Path(directory_name) / "job.sh"
        script_path.write_text(f"#!/bin/bash\n{header_line}\necho hello\n", encoding="utf-8")
        was_submitted = job_manager.submit_job(
            directory=directory_name,
            file_name=script_path.name,
            check_status=True,
        )
        assert was_submitted == submit_cmd.called
    return was_submitted


def _load_job_tag(
    *,
    job_manager: types.ModuleType,
    script_text: str,
) -> str | None:
    with tempfile.TemporaryDirectory() as directory_name:
        script_path = pathlib.Path(directory_name) / "job.sh"
        script_path.write_text(script_text, encoding="utf-8")
        if job_manager is pbs_manager:
            return pbs_manager.load_job_tag_from_pbs_script(script_path)
        else:
            return slurm_manager.load_job_tag_from_slurm_script(file_path=script_path)


##
## === TEST SUITE
##


class TestSubmitJob_CheckStatus(unittest.TestCase):

    def test_own_queued_job_is_skipped(
        self,
    ):
        for job_manager, header_line, queue_text in (
            (
                pbs_manager,
                "#PBS -N turb",
                _make_pbs_queue_text(
                    owner_name=_USER_NAME,
                    job_tag="turb",
                ),
            ),
            (slurm_manager, "#SBATCH --job-name=turb", "12,turb"),
            (slurm_manager, "#SBATCH --job-name turb", "12,turb"),
            (slurm_manager, "#SBATCH -J turb", "12,turb"),
        ):
            with self.subTest(header_line=header_line):
                self.assertFalse(
                    _submit_with_queue(
                        job_manager=job_manager,
                        header_line=header_line,
                        queue_text=queue_text,
                    ),
                )

    def test_same_name_from_another_user_is_submitted(
        self,
    ):
        self.assertTrue(
            _submit_with_queue(
                job_manager=pbs_manager,
                header_line="#PBS -N turb",
                queue_text=_make_pbs_queue_text(
                    owner_name="someone_else",
                    job_tag="turb",
                ),
            ),
        )

    def test_other_own_job_is_submitted(
        self,
    ):
        for job_manager, header_line, queue_text in (
            (
                pbs_manager,
                "#PBS -N turb",
                _make_pbs_queue_text(
                    owner_name=_USER_NAME,
                    job_tag="turb_2",
                ),
            ),
            (slurm_manager, "#SBATCH -J turb", "12,turb_2"),
        ):
            with self.subTest(header_line=header_line):
                self.assertTrue(
                    _submit_with_queue(
                        job_manager=job_manager,
                        header_line=header_line,
                        queue_text=queue_text,
                    ),
                )


class TestLoadQueuedJobs_Pbs(unittest.TestCase):

    def test_returns_only_own_jobs(
        self,
    ):
        queue_text = "\n".join(
            [
                _make_pbs_queue_text(
                    owner_name=_USER_NAME,
                    job_tag="first",
                ),
                _make_pbs_queue_text(
                    owner_name="someone_else",
                    job_tag="second",
                ),
                _make_pbs_queue_text(
                    owner_name=_USER_NAME,
                    job_tag="third",
                ),
            ],
        )
        with (
                unittest.mock.patch("getpass.getuser", return_value=_USER_NAME),
                unittest.mock.patch.object(
                    manage_shell,
                    "query_cmd_and_capture_output",
                    return_value=queue_text,
                ),
        ):
            queued_jobs = pbs_manager.load_queued_jobs()
        self.assertEqual(queued_jobs, [("12", "first"), ("12", "third")])


class TestLoadJobTag(unittest.TestCase):

    def _check_job_tag(
        self,
        *,
        header_lines: list[str],
        expected_job_tag: str | None,
    ) -> None:
        """Check both schedulers, with `<prefix>` and `<name>` replaced by what each one uses."""
        for job_manager, directive_prefix, name_option in (
            (pbs_manager, "#PBS", "-N"),
            (slurm_manager, "#SBATCH", "-J"),
        ):
            script_text = "\n".join(["#!/bin/bash", *header_lines, ""])
            script_text = script_text.replace("<prefix>", directive_prefix).replace("<name>", name_option)
            with self.subTest(script_text=script_text):
                self.assertEqual(
                    _load_job_tag(
                        job_manager=job_manager,
                        script_text=script_text,
                    ),
                    expected_job_tag,
                )

    def test_commented_out_directive_is_skipped(
        self,
    ):
        self._check_job_tag(
            header_lines=["## <prefix> <name> old", "#<prefix> <name> older", "<prefix> <name> new"],
            expected_job_tag="new",
        )

    def test_directive_after_first_command_is_skipped(
        self,
    ):
        self._check_job_tag(
            header_lines=["", "echo hello", "<prefix> <name> late"],
            expected_job_tag=None,
        )

    def test_name_among_other_options(
        self,
    ):
        self._check_job_tag(
            header_lines=["<prefix> -q fast <name> turb -m a  # a comment"],
            expected_job_tag="turb",
        )

    def test_name_attached_to_option(
        self,
    ):
        self._check_job_tag(
            header_lines=["<prefix> <name>turb"],
            expected_job_tag="turb",
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
