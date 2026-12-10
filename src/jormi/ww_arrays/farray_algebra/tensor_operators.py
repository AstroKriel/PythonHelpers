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
from jormi.ww_arrays.farray_algebra import farray_types

##
## === INTERNAL HELPERS
##


def _ensure_shared_locations(
    *,
    varray: NDArray[Any],
    r2tarray: NDArray[Any],
) -> None:
    farray_types.ensure_varray(
        varray=varray,
        param_name="<varray>",
    )
    farray_types.ensure_r2tarray(
        r2tarray=r2tarray,
        param_name="<r2tarray>",
    )
    if varray.shape[1:] != r2tarray.shape[2:]:
        raise ValueError(
            "`<varray>` and `<r2tarray>` must share a location shape:"
            f" got varray.shape={varray.shape},"
            f" r2tarray.shape={r2tarray.shape}.",
        )


##
## === RANK-2 TENSOR ARRAY OPERATORS
##


def compute_r2tarray_trace(
    r2tarray: NDArray[Any],
) -> NDArray[Any]:
    """Compute T_ii at each location; r2tarray has shape (3, 3, *location_shape)."""
    farray_types.ensure_r2tarray(
        r2tarray=r2tarray,
        param_name="<r2tarray>",
    )
    return numpy.trace(
        r2tarray,
        axis1=0,
        axis2=1,
    )


def compute_r2tarray_symmetric_part(
    r2tarray: NDArray[Any],
) -> NDArray[Any]:
    """Compute (T_ij + T_ji) / 2 at each location."""
    farray_types.ensure_r2tarray(
        r2tarray=r2tarray,
        param_name="<r2tarray>",
    )
    return 0.5 * (r2tarray + numpy.swapaxes(r2tarray, 0, 1))


def compute_r2tarray_antisymmetric_part(
    r2tarray: NDArray[Any],
) -> NDArray[Any]:
    """Compute (T_ij - T_ji) / 2 at each location."""
    farray_types.ensure_r2tarray(
        r2tarray=r2tarray,
        param_name="<r2tarray>",
    )
    return 0.5 * (r2tarray - numpy.swapaxes(r2tarray, 0, 1))


def compute_r2tarray_traceless_symmetric_part(
    r2tarray: NDArray[Any],
) -> NDArray[Any]:
    """
    Compute (T_ij + T_ji) / 2 - (1/3) delta_ij T_kk at each location.

    Applied to a velocity gradient grad[j, i] = d_i u_j this is the traceless strain-rate tensor S_ij.
    """
    farray_types.ensure_r2tarray(
        r2tarray=r2tarray,
        param_name="<r2tarray>",
    )
    dtype = numpy.result_type(r2tarray.dtype, numpy.float64)
    trace_sarray = compute_r2tarray_trace(r2tarray)
    symmetric_r2tarray = compute_r2tarray_symmetric_part(r2tarray)
    identity_matrix = numpy.eye(3, dtype=dtype)
    isotropic_r2tarray = numpy.einsum(
        "ij,...->ji...",
        identity_matrix,
        trace_sarray,
        optimize=True,
    )
    del trace_sarray
    traceless_symmetric_r2tarray = symmetric_r2tarray - (1.0 / 3.0) * isotropic_r2tarray
    del symmetric_r2tarray, isotropic_r2tarray
    return traceless_symmetric_r2tarray


def compute_varray_r2tarray_double_dot(
    *,
    varray: NDArray[Any],
    r2tarray: NDArray[Any],
) -> NDArray[Any]:
    """
    Compute v_i v_j T_ij at each location: the double contraction of a rank-2 tensor
    against the same vector on both indices.

    varray has shape (3, *location_shape); r2tarray has shape (3, 3, *location_shape).
    """
    _ensure_shared_locations(
        varray=varray,
        r2tarray=r2tarray,
    )
    return numpy.einsum(
        "i...,j...,ij...->...",
        varray,
        varray,
        r2tarray,
        optimize=True,
    )


def compute_r2tarray_varray_contraction(
    *,
    r2tarray: NDArray[Any],
    varray: NDArray[Any],
) -> NDArray[Any]:
    """
    Compute T_ji v_i at each location: the contraction of the second tensor index with a vector.

    Applied to a gradient grad[j, i] = d_i f_j this is the directional derivative v_i d_i f_j.
    """
    _ensure_shared_locations(
        varray=varray,
        r2tarray=r2tarray,
    )
    return numpy.einsum(
        "i...,ji...->j...",
        varray,
        r2tarray,
        optimize=True,
    )


def compute_r2tarray_magnitude(
    r2tarray: NDArray[Any],
) -> NDArray[Any]:
    """Compute the Frobenius norm |T| = sqrt(T_ij T_ij) at each location."""
    farray_types.ensure_r2tarray(
        r2tarray=r2tarray,
        param_name="<r2tarray>",
    )
    magnitude_sarray = numpy.einsum(
        "ij...,ij...->...",
        r2tarray,
        r2tarray,
        optimize=True,
    )
    numpy.sqrt(magnitude_sarray, out=magnitude_sarray)
    return magnitude_sarray


## } MODULE
