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
from jormi.ww_arrays import allocate_farrays, guard_nonfinite_values
from jormi.ww_arrays.farray_algebra import farray_types
from jormi.ww_validation import validate_arrays

##
## === VECTOR ARRAY OPERATORS
##


def compute_sum_of_varray_comps_squared(
    varray: NDArray[Any],
    *,
    out_sarray: NDArray[Any] | None = None,
    tmp_sarray: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """
    Compute `v_i v_i` at each location.

    `varray` has shape `(3, *location_shape)`; the result has shape `location_shape`.
    """
    farray_types.ensure_varray(
        varray=varray,
        param_name="<varray>",
    )
    location_shape = varray.shape[1:]
    dtype = numpy.result_type(varray.dtype, numpy.float64)
    out_sarray = allocate_farrays.ensure_farray_metadata(
        farray_shape=location_shape,
        farray=out_sarray,
        dtype=dtype,
    )
    tmp_sarray = allocate_farrays.ensure_farray_metadata(
        farray_shape=location_shape,
        farray=tmp_sarray,
        dtype=dtype,
    )
    ## out = v_x^2
    numpy.multiply(
        varray[0],
        varray[0],
        out=out_sarray,
    )
    ## tmp = v_y^2
    numpy.multiply(
        varray[1],
        varray[1],
        out=tmp_sarray,
    )
    ## out = v_x^2 + v_y^2
    numpy.add(
        out_sarray,
        tmp_sarray,
        out=out_sarray,
    )
    ## tmp = v_z^2
    numpy.multiply(
        varray[2],
        varray[2],
        out=tmp_sarray,
    )
    ## out = v_x^2 + v_y^2 + v_z^2
    numpy.add(
        out_sarray,
        tmp_sarray,
        out=out_sarray,
    )
    return out_sarray


def compute_dot_over_varray_comps(
    *,
    f_varray: NDArray[Any],
    g_varray: NDArray[Any],
    out_sarray: NDArray[Any] | None = None,
    tmp_sarray: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """
    Compute `f_i g_i` at each location.

    `f_varray` and `g_varray` have shape `(3, *location_shape)`; the result has shape `location_shape`.
    """
    farray_types.ensure_varray(
        varray=f_varray,
        param_name="<f_varray>",
    )
    farray_types.ensure_varray(
        varray=g_varray,
        param_name="<g_varray>",
    )
    validate_arrays.ensure_same_shape(
        array_a=f_varray,
        array_b=g_varray,
        param_name_a="<f_varray>",
        param_name_b="<g_varray>",
    )
    location_shape = f_varray.shape[1:]
    dtype = numpy.result_type(f_varray.dtype, g_varray.dtype)
    out_sarray = allocate_farrays.ensure_farray_metadata(
        farray_shape=location_shape,
        farray=out_sarray,
        dtype=dtype,
    )
    tmp_sarray = allocate_farrays.ensure_farray_metadata(
        farray_shape=location_shape,
        farray=tmp_sarray,
        dtype=dtype,
    )
    ## out = f_x g_x
    numpy.multiply(
        f_varray[0],
        g_varray[0],
        out=out_sarray,
    )
    ## tmp = f_y g_y
    numpy.multiply(
        f_varray[1],
        g_varray[1],
        out=tmp_sarray,
    )
    ## out += f_y g_y
    numpy.add(
        out_sarray,
        tmp_sarray,
        out=out_sarray,
    )
    ## tmp = f_z g_z
    numpy.multiply(
        f_varray[2],
        g_varray[2],
        out=tmp_sarray,
    )
    ## out += f_z g_z
    numpy.add(
        out_sarray,
        tmp_sarray,
        out=out_sarray,
    )
    return out_sarray


def compute_varray_cross_product(
    *,
    f_varray: NDArray[Any],
    g_varray: NDArray[Any],
    out_varray: NDArray[Any] | None = None,
    tmp_sarray: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """Compute `epsilon_ijk f_j g_k` at each location; all vector arrays have shape `(3, *location_shape)`."""
    farray_types.ensure_varray(
        varray=f_varray,
        param_name="<f_varray>",
    )
    farray_types.ensure_varray(
        varray=g_varray,
        param_name="<g_varray>",
    )
    validate_arrays.ensure_same_shape(
        array_a=f_varray,
        array_b=g_varray,
        param_name_a="<f_varray>",
        param_name_b="<g_varray>",
    )
    location_shape = f_varray.shape[1:]
    dtype = numpy.result_type(f_varray.dtype, g_varray.dtype)
    cross_varray = allocate_farrays.ensure_farray_metadata(
        farray_shape=f_varray.shape,
        dtype=dtype,
        farray=out_varray,
    )
    tmp_sarray = allocate_farrays.ensure_farray_metadata(
        farray_shape=location_shape,
        dtype=dtype,
        farray=tmp_sarray,
    )
    ## cross_x = f_y g_z - f_z g_y
    numpy.multiply(
        f_varray[1],
        g_varray[2],
        out=cross_varray[0],
    )
    numpy.multiply(
        f_varray[2],
        g_varray[1],
        out=tmp_sarray,
    )
    numpy.subtract(
        cross_varray[0],
        tmp_sarray,
        out=cross_varray[0],
    )
    ## cross_y = f_z g_x - f_x g_z
    numpy.multiply(
        f_varray[2],
        g_varray[0],
        out=cross_varray[1],
    )
    numpy.multiply(
        f_varray[0],
        g_varray[2],
        out=tmp_sarray,
    )
    numpy.subtract(
        cross_varray[1],
        tmp_sarray,
        out=cross_varray[1],
    )
    ## cross_z = f_x g_y - f_y g_x
    numpy.multiply(
        f_varray[0],
        g_varray[1],
        out=cross_varray[2],
    )
    numpy.multiply(
        f_varray[1],
        g_varray[0],
        out=tmp_sarray,
    )
    numpy.subtract(
        cross_varray[2],
        tmp_sarray,
        out=cross_varray[2],
    )
    return cross_varray


def compute_varray_magnitude(
    varray: NDArray[Any],
    *,
    out_sarray: NDArray[Any] | None = None,
    tmp_sarray: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """
    Compute `|v| = sqrt(v_i v_i)` at each location.

    `varray` has shape `(3, *location_shape)`; the result has shape `location_shape`.
    """
    v_magn_sarray = compute_sum_of_varray_comps_squared(
        varray=varray,
        out_sarray=out_sarray,
        tmp_sarray=tmp_sarray,
    )
    numpy.sqrt(v_magn_sarray, out=v_magn_sarray)
    return v_magn_sarray


def compute_varray_normalized(
    varray: NDArray[Any],
    *,
    out_varray: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """
    Compute the unit vector `v / |v|` at each location.

    A location where `|v| == 0` has no well-defined direction; it is zeroed rather than left as nan or inf.
    """
    farray_types.ensure_varray(
        varray=varray,
        param_name="<varray>",
    )
    dtype = numpy.result_type(varray.dtype, numpy.float64)
    v_magn_sarray = compute_varray_magnitude(varray)
    out_varray = allocate_farrays.ensure_farray_metadata(
        farray_shape=varray.shape,
        farray=out_varray,
        dtype=dtype,
    )
    with guard_nonfinite_values.suppress_divide_warnings():
        numpy.divide(
            varray,
            v_magn_sarray[numpy.newaxis, ...],
            out=out_varray,
        )
    guard_nonfinite_values.make_nonfinites_zero(out_varray)
    return out_varray


## } MODULE
