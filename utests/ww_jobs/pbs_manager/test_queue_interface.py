## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest

## local
from jormi.ww_jobs.pbs_manager import _queue_interface

##
## === HELPERS
##


def _write_job_script(
    *,
    directory: pathlib.Path,
    script_content: str,
) -> pathlib.Path:
    file_path = directory / "job.sh"
    file_path.write_text(script_content, encoding="utf-8")
    return file_path


##
## === TEST SUITE
##


class TestLoadJobTagFromPbsScript(unittest.TestCase):

    def test_returns_job_name(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory_name:
            file_path = _write_job_script(
                directory=pathlib.Path(directory_name),
                script_content="#!/bin/bash\n#PBS -N run_042\n",
            )
            self.assertEqual(_queue_interface.load_job_tag_from_pbs_script(file_path), "run_042")

    def test_missing_job_name_returns_none(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory_name:
            file_path = _write_job_script(
                directory=pathlib.Path(directory_name),
                script_content="#!/bin/bash\n#PBS -N\n",
            )
            self.assertIsNone(_queue_interface.load_job_tag_from_pbs_script(file_path))

    def test_no_name_directive_returns_none(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory_name:
            file_path = _write_job_script(
                directory=pathlib.Path(directory_name),
                script_content="#!/bin/bash\necho hello\n",
            )
            self.assertIsNone(_queue_interface.load_job_tag_from_pbs_script(file_path))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
