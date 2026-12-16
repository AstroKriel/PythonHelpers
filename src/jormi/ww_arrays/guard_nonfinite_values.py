## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (remote)
from huginn import manage_log

## local
from jormi import ww_lists
from jormi.ww_validation import validate_arrays

##
## === ARRAY VALUE CHECKS
##


def check_array_has_zero_values(
    array: NDArray[Any],
    *,
    param_name: str = "<array>",
    raise_error: bool = True,
) -> bool:
    """
    Check whether `array` contains zero-valued cells that would cause undefined division.

    Returns `True` if zeros were found, `False` otherwise. When zeros are found,
    raises `ValueError` if `raise_error=True` (default), else logs a warning.
    """
    num_zeros = int(
        numpy.count_nonzero(
            array == 0.0,
        ),
    )
    if num_zeros == 0:
        return False
    else:
        msg = (
            f"{param_name} contains {num_zeros} zero-valued cell(s); "
            "division by zero will produce inf/nan values (zeroed automatically). "
            "Inspect your simulation data if this is unexpected."
        )
        if raise_error:
            raise ValueError(msg)
        manage_log.log_outcome(
            msg,
            status=manage_log.OutcomeStatus.WARNING,
        )
        return True


def check_array_has_nonfinite_values(
    array: NDArray[Any],
    *,
    param_name: str = "<array>",
    check_nan: bool = True,
    check_posinf: bool = True,
    check_neginf: bool = True,
    raise_error: bool = True,
) -> bool:
    """
    Check whether `array` contains non-finite values (nan, +inf, -inf).

    Each type is individually opt-in/out via `check_nan`, `check_posinf`, `check_neginf`.
    Returns `True` if any enabled type was found, `False` otherwise. When one is found,
    raises `ValueError` if `raise_error=True` (default), else logs a warning.
    """
    troubled_findings: list[str] = []
    if check_nan:
        num_nans = int(
            numpy.count_nonzero(
                numpy.isnan(
                    array,
                ),
            ),
        )
        if num_nans > 0:
            troubled_findings.append(f"{num_nans} nan")
    if check_posinf:
        num_posinf = int(
            numpy.count_nonzero(
                numpy.isposinf(
                    array,
                ),
            ),
        )
        if num_posinf > 0:
            troubled_findings.append(f"{num_posinf} +inf")
    if check_neginf:
        num_neginf = int(
            numpy.count_nonzero(
                numpy.isneginf(
                    array,
                ),
            ),
        )
        if num_neginf > 0:
            troubled_findings.append(f"{num_neginf} -inf")
    if not troubled_findings:
        return False
    else:
        msg = (
            f"{param_name} contains non-finite values ({ww_lists.format_list_as_string(elems=troubled_findings)}); "
            "these will be zeroed automatically. "
            "Inspect your simulation data if this is unexpected."
        )
        if raise_error:
            raise ValueError(msg)
        manage_log.log_outcome(
            msg,
            status=manage_log.OutcomeStatus.WARNING,
        )
        return True


##
## === NON-FINITE HANDLING
##


def zero_nonfinite_values_inplace(
    array: NDArray[Any],
    *,
    zero_nan: bool = True,
    zero_posinf: bool = True,
    zero_neginf: bool = True,
) -> None:
    """
    Replace non-finite values in `array` with zero, in-place.

    Each type is individually opt-in/out via `zero_nan`, `zero_posinf`, `zero_neginf`.
    """
    validate_arrays.ensure_array(
        array=array,
        param_name="array",
    )
    if zero_nan:
        array[numpy.isnan(array)] = 0.0
    if zero_posinf:
        array[numpy.isposinf(array)] = 0.0
    if zero_neginf:
        array[numpy.isneginf(array)] = 0.0


def suppress_divide_and_invalid_warnings() -> numpy.errstate:
    """Return a context manager that suppresses NumPy divide-by-zero and invalid-value warnings."""
    return numpy.errstate(
        divide="ignore",
        invalid="ignore",
    )


def compute_safe_log10(
    array: NDArray[Any],
) -> NDArray[Any]:
    """Compute log10 of `array`, returning NaN for non-positive values."""
    validate_arrays.ensure_array(
        array=array,
        param_name="array",
    )
    ## pre-fill with NaN (dtype=float ensures this works even for integer arrays)
    result = numpy.full_like(array, numpy.nan, dtype=float)
    numpy.log10(
        array,
        out=result,
        where=(array > 0),
    )
    return result


## } MODULE
