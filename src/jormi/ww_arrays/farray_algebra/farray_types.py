## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any, TypeAlias

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_validation import (
    validate_arrays,
    validate_tolerances,
    validate_types,
)

##
## === TYPE ALIASES
##

FieldArray: TypeAlias = NDArray[Any]

##
## === SHAPE VALIDATION
##


def ensure_varray(
    varray: NDArray[Any],
    *,
    param_name: str = "<varray>",
) -> None:
    """Ensure `varray` has shape `(3, *shape)` with at least one axis after the components."""
    validate_arrays.ensure_array(
        array=varray,
        param_name=param_name,
    )
    if (varray.ndim < 2) or (varray.shape[0] != 3):
        raise ValueError(
            f"`{param_name}` must have shape (3, *shape);"
            f" got shape={varray.shape}.",
        )


def ensure_r2tarray(
    r2tarray: NDArray[Any],
    *,
    param_name: str = "<r2tarray>",
) -> None:
    """Ensure `r2tarray` has shape `(3, 3, *shape)` with at least one axis after the components."""
    validate_arrays.ensure_array(
        array=r2tarray,
        param_name=param_name,
    )
    if (r2tarray.ndim < 3) or (r2tarray.shape[:2] != (3, 3)):
        raise ValueError(
            f"`{param_name}` must have shape (3, 3, *shape);"
            f" got shape={r2tarray.shape}.",
        )


def ensure_matching_varray_r2tarray_shapes(
    *,
    varray: NDArray[Any],
    r2tarray: NDArray[Any],
    varray_name: str = "<varray>",
    r2tarray_name: str = "<r2tarray>",
) -> None:
    """Ensure the axes after the component axes of `varray` and `r2tarray` match."""
    ensure_varray(
        varray=varray,
        param_name=varray_name,
    )
    ensure_r2tarray(
        r2tarray=r2tarray,
        param_name=r2tarray_name,
    )
    validate_arrays.ensure_same_shape(
        array_a=varray[0],
        array_b=r2tarray[0, 0],
        param_name_a=f"{varray_name}[0]",
        param_name_b=f"{r2tarray_name}[0, 0]",
    )


def ensure_unit_magnitude_varray(
    varray: NDArray[Any],
    *,
    tolerance: validate_tolerances.Tolerance = validate_tolerances.DEFAULT_TOLERANCE,
    param_name: str = "<varray>",
) -> None:
    """
    Ensure every vector in `varray` has unit magnitude.

    Raises `ValueError` if any magnitude is non-finite or deviates from 1 by more than
    `tolerance` allows.
    """
    validate_types.ensure_type(
        param=tolerance,
        valid_types=validate_tolerances.Tolerance,
        param_name="tolerance",
    )
    ensure_varray(
        varray=varray,
        param_name=param_name,
    )
    v_magn_sq_sarray = numpy.einsum("i...,i...->...", varray, varray)
    if not numpy.all(numpy.isfinite(v_magn_sq_sarray)):
        raise ValueError(
            f"`{param_name}` should not contain any NaN/Inf magnitudes.",
        )
    max_error = float(
        numpy.max(
            numpy.abs(
                numpy.sqrt(v_magn_sq_sarray) - 1.0,
            ),
        ),
    )
    allowed_difference = tolerance.get_allowed_difference(reference_value=1.0)
    if max_error > allowed_difference:
        raise ValueError(
            f"`{param_name}` magnitude deviates from unit-magnitude=1.0 by"
            f" max(error)={max_error:.3e} (allowed difference={allowed_difference:.3e}).",
        )


## } MODULE
