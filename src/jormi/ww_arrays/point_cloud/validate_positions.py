## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
from numpy.typing import NDArray

## personal
from heimdall import (
    bounds_types,
    validate_arrays,
    validate_types,
)

##
## === POSITION CHECKS
##


def ensure_positions_in_domain(
    *,
    positions: NDArray[Any],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
    param_name: str = "<positions>",
) -> None:
    """
    Ensure `positions`, shape (num_sdims, num_points), lie in `[lower, upper)` along each periodic
    axis and in `[lower, upper]` along each open one.
    """
    validate_arrays.ensure_dims(
        array=positions,
        num_dims=2,
        param_name=param_name,
    )
    num_sdims = positions.shape[0]
    validate_types.ensure_sequence(
        param=periodicity,
        param_name="periodicity",
        seq_length=num_sdims,
        valid_seq_types=validate_types.RuntimeTypes.Sequences.TupleLike,
        valid_elem_types=validate_types.RuntimeTypes.Booleans.BooleanLike,
    )
    validate_types.ensure_sequence(
        param=domain_bounds,
        param_name="domain_bounds",
        seq_length=num_sdims,
        valid_seq_types=validate_types.RuntimeTypes.Sequences.TupleLike,
        valid_elem_types=bounds_types.StrictlyIncreasingBounds,
    )
    for axis_index in range(num_sdims):
        axis_bounds = domain_bounds[axis_index]
        axis_positions = positions[axis_index]
        is_above_lower_bound = (axis_positions >= axis_bounds.lower)
        if periodicity[axis_index]:
            is_below_upper_bound = (axis_positions < axis_bounds.upper)
            allowed_interval = f"[{axis_bounds.lower}, {axis_bounds.upper})"
        else:
            is_below_upper_bound = (axis_positions <= axis_bounds.upper)
            allowed_interval = f"[{axis_bounds.lower}, {axis_bounds.upper}]"
        is_in_domain = is_above_lower_bound & is_below_upper_bound
        if not is_in_domain.all():
            raise ValueError(
                f"`{param_name}` along axis {axis_index} must lie in {allowed_interval};"
                f" got values in [{axis_positions.min()}, {axis_positions.max()}].",
            )


## } MODULE
