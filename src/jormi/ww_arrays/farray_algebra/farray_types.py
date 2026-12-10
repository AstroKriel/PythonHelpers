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
from jormi.ww_validation import validate_arrays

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
    """Ensure `varray` has a leading component axis of length 3 followed by at least one location axis."""
    validate_arrays.ensure_array(
        array=varray,
        param_name=param_name,
    )
    if (varray.ndim < 2) or (varray.shape[0] != 3):
        raise ValueError(
            f"`{param_name}` must have shape (3, *location_shape);"
            f" got shape={varray.shape}.",
        )


def ensure_r2tarray(
    r2tarray: NDArray[Any],
    *,
    param_name: str = "<r2tarray>",
) -> None:
    """Ensure `r2tarray` has two leading component axes of length 3 followed by at least one location axis."""
    validate_arrays.ensure_array(
        array=r2tarray,
        param_name=param_name,
    )
    if (r2tarray.ndim < 3) or (r2tarray.shape[:2] != (3, 3)):
        raise ValueError(
            f"`{param_name}` must have shape (3, 3, *location_shape);"
            f" got shape={r2tarray.shape}.",
        )


def ensure_uvarray_magnitude(
    varray: NDArray[Any],
    *,
    tol: float = 1e-6,
    param_name: str = "<varray>",
) -> None:
    """
    Ensure every vector in `varray` has unit magnitude.

    Raises `ValueError` if any magnitude is non-finite or deviates from 1 by more than `tol`.
    """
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
    if max_error > tol:
        raise ValueError(
            f"`{param_name}` magnitude deviates from unit-magnitude=1.0 by"
            f" max(error)={max_error:.3e} (tol={tol}).",
        )


## } MODULE
