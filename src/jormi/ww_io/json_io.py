## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import copy
import json
from pathlib import Path
from typing import Any

## third-party
import numpy

## personal (remote)
from huginn import manage_log

## local
from jormi.ww_dicts import merge_dicts
from jormi.ww_fns import fn_decorators
from jormi.ww_io import manage_io
from jormi.ww_validation import validate_types

##
## === FUNCTIONS
##


def load_json_file_as_dict(
    file_path: str | Path,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Load a JSON file at `file_path` as a dictionary."""
    validate_types.ensure_bool(
        param=verbose,
        param_name="verbose",
        allow_none=False,
    )
    file_path = manage_io.as_file_path_with_suffix(
        file_path=file_path,
        suffix=".json",
    )
    if not file_path.is_file():
        raise FileNotFoundError(f"no json-file found: {file_path}.")
    if verbose:
        manage_log.log_task(f"Reading json-file: {file_path}")
    with open(
            file=file_path,
            mode="r",
            encoding="utf-8",
    ) as file_pointer:
        data = json.load(file_pointer)
    validate_types.ensure_dict(
        param=data,
        param_name="JSON root object",
        allow_none=False,
    )
    return copy.deepcopy(data)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars, arrays, and WarnIfUnused wrappers."""

    def default(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        param: Any,
    ) -> Any:
        if isinstance(param, numpy.integer):
            return int(param)
        elif isinstance(param, numpy.floating):
            return float(param)
        elif isinstance(param, numpy.bool_):
            return bool(param)
        elif isinstance(param, numpy.ndarray):
            return param.tolist()
        elif isinstance(param, fn_decorators.WarnIfUnused):
            return param.unwrap()
        else:
            return super().default(param)


def save_dict_to_json_file(
    *,
    file_path: str | Path,
    input_dict: dict[str, Any],
    overwrite: bool = False,
    verbose: bool = True,
) -> None:
    """
    Save `input_dict` to a JSON file at `file_path`.

    Parameters
    ---
    - `overwrite`:
        Overwrite the file when `True`; recursively merge into the existing dictionary
        when `False` and the file already exists.
    """
    validate_types.ensure_bool(
        param=overwrite,
        param_name="overwrite",
        allow_none=False,
    )
    validate_types.ensure_bool(
        param=verbose,
        param_name="verbose",
        allow_none=False,
    )
    file_path = manage_io.as_file_path_with_suffix(
        file_path=file_path,
        suffix=".json",
    )
    validate_types.ensure_dict(
        param=input_dict,
        param_name="input_dict",
        allow_none=False,
    )
    file_exists = file_path.is_file()
    if file_exists and not overwrite:
        _merge_dict_into_json_file(
            file_path=file_path,
            input_dict=input_dict,
        )
        if verbose:
            manage_log.log_outcome(
                "Updated json-file (merged dictionaries).",
                status=manage_log.OutcomeStatus.SUCCESS,
                items={
                    "file": str(file_path),
                    "mode": "merge",
                },
            )
    else:
        _dump_dict_to_json(
            file_path=file_path,
            input_dict=input_dict,
        )
        if verbose:
            if (file_exists and overwrite):
                mode = "overwrite"
                msg_text = "Overwrote existing json-file."
            else:
                mode = "create"
                msg_text = "Saved new json-file."
            manage_log.log_outcome(
                msg_text,
                status=manage_log.OutcomeStatus.SUCCESS,
                items={
                    "file": str(file_path),
                    "mode": mode,
                },
            )


def _dump_dict_to_json(
    *,
    file_path: str | Path,
    input_dict: dict[str, Any],
) -> None:
    file_path = manage_io.as_file_path_with_suffix(
        file_path=file_path,
        suffix=".json",
    )
    with open(
            file=file_path,
            mode="w",
            encoding="utf-8",
    ) as file_pointer:
        json.dump(
            obj=input_dict,
            fp=file_pointer,
            cls=NumpyEncoder,
            sort_keys=True,
            indent=2,
        )


def _merge_dict_into_json_file(
    *,
    file_path: str | Path,
    input_dict: dict[str, Any],
) -> None:
    """Merge `input_dict` into an existing JSON file."""
    old_dict = load_json_file_as_dict(
        file_path=file_path,
        verbose=False,
    )
    merged_dict = merge_dicts(
        dict_a=old_dict,
        dict_b=input_dict,
    )
    _dump_dict_to_json(
        file_path=file_path,
        input_dict=merged_dict,
    )


## } MODULE
