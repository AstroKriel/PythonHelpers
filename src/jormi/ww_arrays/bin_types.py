## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal
from heimdall import (
    bounds_types,
    tolerance_types,
    validate_arrays,
    validate_types,
)

##
## === CONSTANTS
##

## how far a center may sit from even spacing, relative to the width of a bin
DEFAULT_SPACING_TOLERANCE: tolerance_types.Tolerance = tolerance_types.Tolerance(relative=1e-6)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Bins:
    """
    Contiguous bins along one axis; they may differ in width.

    The edges define the bins, and everything else is derived from them. Centers alone cannot: when the widths differ,
    many sets of edges share them.

    Fields
    ---
    - `bin_edges`:
        At least two finite, strictly increasing values. Each bin includes its lower edge and excludes its upper edge,
        except the last bin, which includes both.
    """

    bin_edges: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        bin_edges = validate_arrays.as_1d_float64_array(
            array_like=self.bin_edges,
            param_name="bin_edges",
            check_finite=True,
        ).copy()
        if bin_edges.size < 2:
            raise ValueError(f"`bin_edges` must hold at least two values; got {bin_edges.size}.")
        validate_arrays.ensure_strictly_increasing_array(
            array=bin_edges,
            param_name="bin_edges",
        )
        ## `frozen` stops reassignment, but not edits to the array
        bin_edges.setflags(write=False)
        object.__setattr__(self, "bin_edges", bin_edges)

    @property
    def num_bins(
        self,
    ) -> int:
        return int(self.bin_edges.size - 1)

    @property
    def bin_centers(
        self,
    ) -> NDArray[Any]:
        """The midpoint of each bin."""
        return 0.5 * (self.bin_edges[:-1] + self.bin_edges[1:])

    @property
    def bin_widths(
        self,
    ) -> NDArray[Any]:
        return numpy.diff(self.bin_edges)

    @property
    def bounds(
        self,
    ) -> bounds_types.StrictlyIncreasingBounds:
        """The outermost bin edges."""
        return bounds_types.StrictlyIncreasingBounds(
            lower=float(self.bin_edges[0]),
            upper=float(self.bin_edges[-1]),
        )

    def get_bin_indices(
        self,
        values: NDArray[Any],
    ) -> NDArray[numpy.int64]:
        """Return the bin index of each value; `-1` below the first bin and `num_bins` above the last."""
        bin_indices = numpy.searchsorted(self.bin_edges, values, side="right") - 1
        value_is_on_last_edge = values == self.bin_edges[-1]
        return numpy.where(value_is_on_last_edge, self.num_bins - 1, bin_indices)

    @classmethod
    def from_uniform_centers(
        cls,
        bin_centers: NDArray[Any],
        *,
        spacing_tolerance: tolerance_types.Tolerance = DEFAULT_SPACING_TOLERANCE,
    ) -> "Bins":
        """
        Create equally wide bins from their centers.

        Centers that are not evenly spaced raise, because they do not say where the edges are. Each may differ from even
        spacing by what `spacing_tolerance` allows for the width of a bin, plus float64 roundoff.
        """
        bin_centers = validate_arrays.as_1d_float64_array(
            array_like=bin_centers,
            param_name="bin_centers",
            check_finite=True,
        )
        validate_types.ensure_type(
            param=spacing_tolerance,
            valid_types=tolerance_types.Tolerance,
            param_name="spacing_tolerance",
        )
        num_bins = bin_centers.size
        if num_bins < 2:
            raise ValueError(f"`bin_centers` must hold at least two values; got {num_bins}.")
        validate_arrays.ensure_strictly_increasing_array(
            array=bin_centers,
            param_name="bin_centers",
        )
        first_center = bin_centers[0]
        last_center = bin_centers[-1]
        bin_width = (last_center - first_center) / (num_bins - 1)
        uniform_centers = numpy.linspace(
            start=first_center,
            stop=last_center,
            num=num_bins,
        )
        largest_difference = float(numpy.max(numpy.abs(bin_centers - uniform_centers)))
        roundoff = 4.0 * numpy.finfo(numpy.float64).eps * float(numpy.max(numpy.abs(bin_centers)))
        allowed_difference = spacing_tolerance.get_allowed_difference(
            reference_value=float(bin_width),
        ) + roundoff
        if largest_difference > allowed_difference:
            raise ValueError(
                f"`bin_centers` must be evenly spaced; got one that is {largest_difference:.3e} away from even spacing,"
                f" where {allowed_difference:.3e} is allowed. Centers do not say where the edges of uneven bins are, so"
                " create `Bins` from their `bin_edges` instead.",
            )
        return cls(
            bin_edges=numpy.linspace(
                start=first_center - 0.5 * bin_width,
                stop=last_center + 0.5 * bin_width,
                num=num_bins + 1,
            ),
        )


## } MODULE
