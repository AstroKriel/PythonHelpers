## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_validation import validate_arrays, validate_types

##
## === ARRAY NORMS
##


def compute_rms(
    array: NDArray[Any],
) -> float:
    """Compute the root-mean-square of a NumPy array."""
    validate_arrays.ensure_nonempty_array(
        array=array,
        param_name="array",
    )
    return float(
        numpy.sqrt(
            numpy.mean(
                numpy.square(
                    array,
                ),
            ),
        ),
    )


def compute_p_norm_of_difference(
    *,
    array_a: NDArray[Any] | list[float],
    array_b: NDArray[Any] | list[float],
    p_norm: float = 2,
    normalise_by_length: bool = False,
) -> float:
    """Compute the p-norm between two arrays and optionally normalise by num_points^(1/p_norm)."""
    ## validate input arrays and scalar options
    array_a = validate_arrays.as_1d_float64_array(
        array_like=array_a,
        param_name="array_a",
        check_finite=True,
    )
    array_b = validate_arrays.as_1d_float64_array(
        array_like=array_b,
        param_name="array_b",
        check_finite=True,
    )
    validate_arrays.ensure_same_shape(
        array_a=array_a,
        array_b=array_b,
        param_name_a="array_a",
        param_name_b="array_b",
    )
    validate_types.ensure_numeric(
        param=p_norm,
        param_name="p_norm",
        allow_none=False,
    )
    validate_types.ensure_bool(
        param=normalise_by_length,
        param_name="normalise_by_length",
        allow_none=False,
    )
    ## early-exit for identical arrays
    if numpy.array_equal(array_a, array_b):
        return 0.0
    else:
        ## compute p-norm value with special cases
        array_diff = numpy.abs(array_a - array_b)
        if p_norm == numpy.inf:
            return float(
                numpy.max(
                    array_diff,
                ),
            )
        elif p_norm == 1:
            value = float(
                numpy.sum(
                    array_diff,
                    dtype=numpy.float64,
                ),
            )
            if normalise_by_length:
                value /= len(array_a)
            return value
        elif p_norm == 0:
            return float(
                numpy.count_nonzero(
                    array_diff,
                ),
            )
        elif p_norm > 0:
            max_diff = float(
                numpy.max(
                    array_diff,
                ),
            )
            if max_diff == 0.0:
                return 0.0
            else:
                scaled_diff = array_diff / max_diff
                value = max_diff * numpy.power(
                    numpy.sum(
                        numpy.power(
                            scaled_diff,
                            p_norm,
                            dtype=numpy.float64,
                        ),
                        dtype=numpy.float64,
                    ),
                    1.0 / p_norm,
                )
                if normalise_by_length:
                    value /= numpy.power(len(array_a), 1.0 / p_norm)
                return float(value)
        else:
            ## validate p-norm choice
            raise ValueError(
                f"`p_norm = {p_norm}` is invalid; should either be positive or infinity.",
            )


## } MODULE
