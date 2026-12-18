## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
from typing import Any
from numpy.typing import NDArray
from scipy.interpolate import make_interp_spline as scipy_make_interp_spline

## personal (remote)
from huginn import manage_log

## local
from jormi.ww_data.series_types import DataSeries
from jormi.ww_validation import validate_arrays, validate_types

##
## === INTERPOLATION FUNCTIONS
##


def interpolate_data_series(
    *,
    data_series: DataSeries,
    x_interp: NDArray[Any],
    spline_order: int = 3,
) -> DataSeries:
    """
    Interpolate a `DataSeries` at new x positions, clipping to the data domain.

    `data_series.x_values` must strictly increase. Any `x_interp` points
    outside the data domain are dropped, with a hint logged. Raises if all
    points are out of bounds.

    Returns a new `DataSeries` of the in-bounds interpolated (x, y) values.
    """
    validate_types.ensure_type(
        param=data_series,
        valid_types=DataSeries,
        param_name="data_series",
    )
    if spline_order not in (1, 2, 3):
        raise ValueError(f"`spline_order` must be 1, 2, or 3; got {spline_order!r}.")
    ## validate x_interp
    x_interp = validate_arrays.as_1d_float64_array(
        x_interp,
        param_name="x_interp",
        check_finite=True,
    )
    validate_arrays.ensure_strictly_increasing_array(
        array=data_series.x_values,
        param_name="data_series.x_values",
    )
    ## clip x_interp to the data domain
    x_bounds = data_series.x_bounds
    in_bounds_mask = (x_bounds.lower <= x_interp) & (x_interp <= x_bounds.upper)
    num_out_of_bounds = int(
        numpy.sum(
            ~in_bounds_mask,
        ),
    )
    if num_out_of_bounds == x_interp.size:
        raise ValueError(
            f"all `x_interp` points are outside the data domain [{x_bounds.lower}, {x_bounds.upper}].",
        )
    if num_out_of_bounds > 0:
        msg_text = f"Dropping {num_out_of_bounds} `x_interp` point(s) outside the data domain [{x_bounds.lower}, {x_bounds.upper}]."
        manage_log.log_note(msg_text)
    ## interpolate
    interpolator = scipy_make_interp_spline(
        data_series.x_values,
        data_series.y_values,
        k=spline_order,
    )
    x_interp_in_bounds = x_interp[in_bounds_mask]
    return DataSeries(
        x_values=x_interp_in_bounds,
        y_values=interpolator(x_interp_in_bounds),
        value_tolerance=data_series.value_tolerance,
    )


## } MODULE
