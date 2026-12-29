## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import enum
import functools
import types
from collections.abc import Mapping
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

## local
from jormi.ww_arrays import guard_nonfinite_values, smooth_2d_arrays

##
## === CONSTANTS
##

## width spanned by the bin centers around a delta, relative to its magnitude (absolute when the delta is zero)
_DELTA_WIDTH: float = 2e-4

##
## === BINNING HELPERS
##


@dataclass(frozen=True)
class _Bins:
    """Contiguous bins along one axis; there is one more edge than there are centers."""

    bin_centers: NDArray[Any]
    bin_edges: NDArray[Any]


def _create_bins_spanning_full_value_range(
    *,
    values: NDArray[Any],
    num_bins: int,
    value_tolerance: tolerance_types.Tolerance,
) -> _Bins:
    """
    Create `num_bins` equally wide bins that start at `min(values)` and end at `max(values)`.

    When `values` are all equal within `value_tolerance`, they are treated as one value (a delta): the value sits
    at the center of one bin and the bin centers span `_DELTA_WIDTH` around it, or twice the allowed difference of
    `value_tolerance` if that is wider.
    """
    ## validate and canonicalise input values and bin configuration
    values = validate_arrays.as_1d_float64_array(
        array_like=values,
        param_name="values",
        check_finite=True,
    )
    validate_types.ensure_finite_int(
        param=num_bins,
        param_name="num_bins",
        allow_none=False,
        require_positive=True,
    )
    if num_bins < 2:
        raise ValueError(f"`num_bins` must be at least 2; got `{num_bins}`.")
    validate_types.ensure_type(
        param=value_tolerance,
        valid_types=tolerance_types.Tolerance,
        param_name="value_tolerance",
    )
    start_value = float(
        numpy.min(
            values,
        ),
    )
    stop_value = float(
        numpy.max(
            values,
        ),
    )
    value_spread = stop_value - start_value
    value_scale = max(abs(start_value), abs(stop_value))
    allowed_difference = value_tolerance.get_allowed_difference(reference_value=value_scale)
    ## values equal within the tolerance are one value: center a bin on it
    if value_spread <= allowed_difference:
        delta_value = 0.5 * (start_value + stop_value)
        if value_scale > 0:
            default_delta_width = _DELTA_WIDTH * value_scale
        else:
            default_delta_width = _DELTA_WIDTH
        ## bins span at least twice the allowed difference, so every value counted as the delta falls inside them
        delta_width = max(default_delta_width, 2.0 * allowed_difference)
        bin_width = delta_width / (num_bins - 1)
        bin_offsets = numpy.arange(
            start=0,
            stop=num_bins,
            dtype=numpy.float64,
        ) - (num_bins // 2)
        bin_centers = delta_value + bin_offsets * bin_width
    else:
        ## otherwise the bins span the value range, which float64 must be able to split into `num_bins` bins
        bin_width = value_spread / num_bins
        bin_centers = numpy.linspace(
            start=start_value + 0.5 * bin_width,
            stop=stop_value - 0.5 * bin_width,
            num=num_bins,
        )
        bin_edges = _compute_bin_edges(bin_centers)
        try:
            validate_arrays.ensure_strictly_increasing_array(
                array=bin_edges,
                param_name="bin_edges",
            )
        except ValueError as error:
            raise ValueError(
                f"`values` span {value_spread:.3e}, too narrow to split into {num_bins} bins; set `value_tolerance` to"
                " treat them as one value, or pass `bin_centers`.",
            ) from error
    ## `EstimatedPDF` also computes its edges from the centers, so the bin widths match; roundoff can put an outermost
    ## edge just inside the value range, which would leave out the end values
    bin_edges = _get_bin_edges_from_centers(bin_centers)
    bin_edges[0] = min(bin_edges[0], start_value)
    bin_edges[-1] = max(bin_edges[-1], stop_value)
    return _Bins(
        bin_centers=bin_centers,
        bin_edges=bin_edges,
    )


def _get_bin_edges_from_centers(
    bin_centers: NDArray[Any],
) -> NDArray[Any]:
    bin_centers = validate_arrays.as_1d_float64_array(
        array_like=bin_centers,
        param_name="bin_centers",
        check_finite=True,
    )
    if bin_centers.size < 2:
        raise ValueError("`bin_centers` must contain at least two values.")
    validate_arrays.ensure_strictly_increasing_array(
        array=bin_centers,
        param_name="bin_centers",
    )
    bin_edges = _compute_bin_edges(bin_centers)
    validate_arrays.ensure_strictly_increasing_array(
        array=bin_edges,
        param_name="bin_edges",
    )
    return bin_edges


def _compute_bin_edges(
    bin_centers: NDArray[Any],
) -> NDArray[Any]:
    """Compute the edges of contiguous bins centred on `bin_centers`."""
    bin_widths = numpy.diff(bin_centers)
    left_bin_edge = bin_centers[0] - 0.5 * bin_widths[0]
    right_bin_edge = bin_centers[-1] + 0.5 * bin_widths[-1]
    return numpy.concatenate(
        [
            numpy.array([left_bin_edge], dtype=numpy.float64),
            bin_centers[:-1] + 0.5 * bin_widths,
            numpy.array([right_bin_edge], dtype=numpy.float64),
        ],
    )


def _get_bins(
    *,
    values: NDArray[Any],
    bin_centers: NDArray[Any] | None,
    num_bins: int | None,
    value_tolerance: tolerance_types.Tolerance,
    bin_centers_name: str,
    num_bins_name: str,
) -> _Bins:
    """Bins along one axis: centered on `bin_centers` as given, or `num_bins` of them spanning the value range."""
    if bin_centers is not None:
        if num_bins is not None:
            raise ValueError(f"only one of `{bin_centers_name}` and `{num_bins_name}` may be given; got both.")
        bin_centers = validate_arrays.as_1d_float64_array(
            array_like=bin_centers,
            param_name=bin_centers_name,
            check_finite=True,
        )
        return _Bins(
            bin_centers=bin_centers,
            bin_edges=_get_bin_edges_from_centers(bin_centers),
        )
    else:
        if num_bins is None:
            raise ValueError(f"one of `{bin_centers_name}` and `{num_bins_name}` must be given; got neither.")
        return _create_bins_spanning_full_value_range(
            values=values,
            num_bins=num_bins,
            value_tolerance=value_tolerance,
        )


def _get_bin_indices(
    *,
    values: NDArray[Any],
    bin_edges: NDArray[Any],
) -> NDArray[numpy.int64]:
    """Bin index of each value inside the bounds; a value on the upper bound belongs to the last bin."""
    bin_indices = numpy.searchsorted(bin_edges, values, side="right") - 1
    return numpy.minimum(bin_indices, len(bin_edges) - 2)


##
## === PROBABILITY OUTSIDE BOUNDS
##

## --- SELECTING VALUES BY REGION


class RegionsRelativeToBounds(enum.Enum):
    """Where a value can lie relative to the outermost bin edges (the bounds) of a PDF along one axis."""

    BELOW = enum.auto()
    INSIDE = enum.auto()
    ABOVE = enum.auto()


@dataclass(frozen=True)
class RegionRelativeToJointBounds:
    row_region: RegionsRelativeToBounds
    col_region: RegionsRelativeToBounds

    @classmethod
    def get_regions_outside_bounds(
        cls,
    ) -> frozenset["RegionRelativeToJointBounds"]:
        return frozenset(
            cls(
                row_region=_row_region,
                col_region=_col_region,
            ) for _row_region in RegionsRelativeToBounds for _col_region in RegionsRelativeToBounds if not (
                (_row_region == RegionsRelativeToBounds.INSIDE) and
                (_col_region == RegionsRelativeToBounds.INSIDE)
            )
        )


def _get_mask_in_region(
    *,
    values: NDArray[Any],
    bin_edges: NDArray[Any],
    region: RegionsRelativeToBounds,
) -> NDArray[numpy.bool_]:
    lower_bound = bin_edges[0]
    upper_bound = bin_edges[-1]
    if region == RegionsRelativeToBounds.BELOW:
        return values < lower_bound
    elif region == RegionsRelativeToBounds.ABOVE:
        return values > upper_bound
    else:
        return (lower_bound <= values) & (values <= upper_bound)


def _get_mask_in_joint_region(
    *,
    row_values: NDArray[Any],
    col_values: NDArray[Any],
    row_edges: NDArray[Any],
    col_edges: NDArray[Any],
    joint_region: RegionRelativeToJointBounds,
) -> NDArray[numpy.bool_]:
    value_is_in_row_region = _get_mask_in_region(
        values=row_values,
        bin_edges=row_edges,
        region=joint_region.row_region,
    )
    value_is_in_col_region = _get_mask_in_region(
        values=col_values,
        bin_edges=col_edges,
        region=joint_region.col_region,
    )
    return value_is_in_row_region & value_is_in_col_region


## --- MEASURING PROBABILITY BY REGION


def _compute_probability_of_selected_values(
    *,
    weights: NDArray[Any],
    total_weight: float,
    value_is_selected: NDArray[numpy.bool_],
) -> float:
    """Probability of the selected values (the fraction of the total weight they account for)."""
    selected_weight = float(
        numpy.sum(
            weights[value_is_selected],
            dtype=numpy.float64,
        ),
    )
    return selected_weight / total_weight


@dataclass(frozen=True)
class ProbabilitiesOutsideBounds:
    """The probability below and above the bounds of a 1D PDF."""

    below: float = 0.0
    above: float = 0.0

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_in_bounds(
            param=self.below,
            min_value=0.0,
            max_value=1.0,
            param_name="below",
        )
        validate_types.ensure_in_bounds(
            param=self.above,
            min_value=0.0,
            max_value=1.0,
            param_name="above",
        )


@dataclass(frozen=True)
class ProbabilitiesOutsideJointBounds:
    """A probability measured in every direction around the joint PDF (each joint region outside the bounds)."""

    probabilities: Mapping[RegionRelativeToJointBounds, float]

    def __post_init__(
        self,
    ) -> None:
        regions_provided = frozenset(self.probabilities.keys())
        regions_outside_bounds = RegionRelativeToJointBounds.get_regions_outside_bounds()
        if regions_provided != regions_outside_bounds:
            raise ValueError("`probabilities` must hold every joint region outside the bounds.")
        for _joint_region, _probability in self.probabilities.items():
            validate_types.ensure_in_bounds(
                param=_probability,
                min_value=0.0,
                max_value=1.0,
                param_name=f"probabilities at {_joint_region}",
            )
        ## store a read-only copy
        object.__setattr__(self, "probabilities", types.MappingProxyType(dict(self.probabilities)))


def _create_zero_probabilities_outside_joint_bounds() -> ProbabilitiesOutsideJointBounds:
    probabilities = {_joint_region: 0.0 for _joint_region in RegionRelativeToJointBounds.get_regions_outside_bounds()}
    return ProbabilitiesOutsideJointBounds(probabilities=probabilities)


##
## === PDF NORMALISATION CHECKS
##


def _ensure_normalised_pdf(
    *,
    bin_centers: NDArray[Any],
    densities: NDArray[Any],
    probability_outside_bounds: float,
) -> None:
    bin_edges = _get_bin_edges_from_centers(bin_centers)
    bin_widths = numpy.diff(bin_edges)
    probability_inside_bounds = float(
        numpy.sum(
            densities * bin_widths,
            dtype=numpy.float64,
        ),
    )
    total_probability = probability_inside_bounds + probability_outside_bounds
    tolerance_types.ensure_close_to(
        param=total_probability,
        target_value=1.0,
        param_name="total_probability",
    )


def _ensure_normalised_joint_pdf(
    *,
    row_centers: NDArray[Any],
    col_centers: NDArray[Any],
    densities: NDArray[Any],
    probability_outside_bounds: float,
) -> None:
    row_edges = _get_bin_edges_from_centers(row_centers)
    col_edges = _get_bin_edges_from_centers(col_centers)
    row_widths = numpy.diff(row_edges)
    col_widths = numpy.diff(col_edges)
    bin_areas = numpy.outer(row_widths, col_widths)
    probability_inside_bounds = float(
        numpy.sum(
            densities * bin_areas,
            dtype=numpy.float64,
        ),
    )
    total_probability = probability_inside_bounds + probability_outside_bounds
    tolerance_types.ensure_close_to(
        param=total_probability,
        target_value=1.0,
        param_name="total_probability",
    )


##
## === ESTIMATE 1D PDF
##


@dataclass(frozen=True)
class EstimatedPDF:
    """
    1D probability density function estimated by binning values.

    Fields
    ---
    - `bin_centers`:
        1D array of bin center positions; must be finite.

    - `densities`:
        1D array of probability densities at each bin center; must be finite, non-negative,
        same length as `bin_centers`, and normalised so the probability inside
        plus the probability outside `bounds` equals 1.

    - `probabilities_outside_bounds`:
        Probability below and above `bounds`; zero for both when not given.
    """

    bin_centers: NDArray[Any]
    densities: NDArray[Any]
    probabilities_outside_bounds: ProbabilitiesOutsideBounds = ProbabilitiesOutsideBounds()

    def __post_init__(
        self,
    ) -> None:
        ## validate the probability outside the bounds
        validate_types.ensure_type(
            param=self.probabilities_outside_bounds,
            valid_types=ProbabilitiesOutsideBounds,
            param_name="probabilities_outside_bounds",
        )
        ## validate input arrays and shapes
        validate_arrays.ensure_1d(
            array=self.bin_centers,
            param_name="bin_centers",
        )
        validate_arrays.ensure_finite_array(
            array=self.bin_centers,
            param_name="bin_centers",
        )
        validate_arrays.ensure_1d(
            array=self.densities,
            param_name="densities",
        )
        validate_arrays.ensure_finite_array(
            array=self.densities,
            param_name="densities",
        )
        validate_arrays.ensure_nonnegative_array(
            array=self.densities,
            param_name="densities",
        )
        validate_arrays.ensure_same_shape(
            array_a=self.bin_centers,
            array_b=self.densities,
            param_name_a="bin_centers",
            param_name_b="densities",
        )
        _ensure_normalised_pdf(
            bin_centers=self.bin_centers,
            densities=self.densities,
            probability_outside_bounds=self.get_probability_outside_bounds(),
        )

    @functools.cached_property
    def bin_edges(
        self,
    ) -> NDArray[Any]:
        return _get_bin_edges_from_centers(self.bin_centers)

    @functools.cached_property
    def log10_densities(
        self,
    ) -> NDArray[Any]:
        """log10 of `densities`; NaN where `densities` is zero."""
        return guard_nonfinite_values.compute_safe_log10(self.densities)

    @property
    def bounds(
        self,
    ) -> bounds_types.StrictlyIncreasingBounds:
        """The outermost bin edges."""
        return bounds_types.StrictlyIncreasingBounds(
            lower=float(self.bin_edges[0]),
            upper=float(self.bin_edges[-1]),
        )

    @property
    def num_bins(
        self,
    ) -> int:
        return self.bin_centers.shape[0]

    def get_probability_outside_bounds(
        self,
        *,
        region: RegionsRelativeToBounds | None = None,
    ) -> float:
        """Probability in `region` (`BELOW` or `ABOVE` the bounds), or in both together when `region` is `None`."""
        validate_types.ensure_type(
            param=region,
            valid_types=RegionsRelativeToBounds,
            param_name="region",
            allow_none=True,
        )
        if region == RegionsRelativeToBounds.INSIDE:
            raise ValueError("`region` must lie outside the bounds; the inside is `densities`.")
        probabilities_outside_bounds = self.probabilities_outside_bounds
        if region is None:
            return probabilities_outside_bounds.below + probabilities_outside_bounds.above
        elif region == RegionsRelativeToBounds.BELOW:
            return probabilities_outside_bounds.below
        else:
            return probabilities_outside_bounds.above


def estimate_pdf(
    *,
    values: NDArray[Any],
    weights: NDArray[Any] | None = None,
    num_bins: int | None = None,
    bin_centers: NDArray[Any] | None = None,
    value_tolerance: tolerance_types.Tolerance = tolerance_types.DEFAULT_VALUE_TOLERANCE,
) -> EstimatedPDF:
    """
    Estimate the 1D probability density function (PDF) of `values`, weighting each by `weights` when given.

    When the bins cover only part of the value range, values beyond the outermost bin edges are not binned; their
    probability is recorded and read through `get_probability_outside_bounds`.

    Parameters
    ---
    - `values`:
        Finite values; non-finite values raise.

    - `weights`:
        Finite and non-negative, one per value; each value counts once when `None`.

    - `num_bins`:
        Number of equally wide bins, the first starting at `min(values)` and the last ending at `max(values)`; give
        this or `bin_centers`, not both.

    - `bin_centers`:
        Sorted bin centers to use as given; give this or `num_bins`, not both.

    - `value_tolerance`:
        Values equal within it are treated as one value and binned as a delta; used only with `num_bins`. The
        default is relative only: it absorbs float64 roundoff but shows roundoff around a zero mean; set `absolute`
        in the units of the data to absorb that too, `Tolerance(relative=1e-6)` for data stored in float32, or
        `Tolerance()` to surface every difference when debugging.
    """
    ## validate inputs
    values = validate_arrays.as_1d_float64_array(
        array_like=values,
        param_name="values",
        check_finite=True,
    )
    validate_arrays.ensure_nonempty_array(
        array=values,
        param_name="values",
    )
    if weights is not None:
        weights = validate_arrays.as_1d_float64_array(
            array_like=weights,
            param_name="weights",
            check_finite=True,
        )
        validate_arrays.ensure_same_shape(
            array_a=values,
            array_b=weights,
            param_name_a="values",
            param_name_b="weights",
        )
        if numpy.any(weights < 0):
            raise ValueError("`weights` must be non-negative.")
    bins = _get_bins(
        values=values,
        bin_centers=bin_centers,
        num_bins=num_bins,
        value_tolerance=value_tolerance,
        bin_centers_name="bin_centers",
        num_bins_name="num_bins",
    )
    ## bin the weights and convert them to densities
    bin_edges = bins.bin_edges
    bin_widths = numpy.diff(bin_edges)
    if weights is None:
        weights = numpy.ones_like(values)
    total_weight = float(
        numpy.sum(
            weights,
            dtype=numpy.float64,
        ),
    )
    if total_weight <= 0:
        raise ValueError("`weights` sum to zero.")
    ## values inside the bounds are binned
    value_is_inside_bounds = _get_mask_in_region(
        values=values,
        bin_edges=bin_edges,
        region=RegionsRelativeToBounds.INSIDE,
    )
    bin_indices = _get_bin_indices(
        values=values[value_is_inside_bounds],
        bin_edges=bin_edges,
    )
    bin_weights = numpy.zeros(len(bins.bin_centers), dtype=numpy.float64)
    numpy.add.at(bin_weights, bin_indices, weights[value_is_inside_bounds])
    if not numpy.any(bin_weights > 0):
        raise ValueError("none of the `values` fell into any bins.")
    densities = bin_weights / (total_weight * bin_widths)
    ## values outside the bounds are recorded by the probability below and above them
    probabilities_outside_bounds = ProbabilitiesOutsideBounds(
        below=_compute_probability_of_selected_values(
            weights=weights,
            total_weight=total_weight,
            value_is_selected=_get_mask_in_region(
                values=values,
                bin_edges=bin_edges,
                region=RegionsRelativeToBounds.BELOW,
            ),
        ),
        above=_compute_probability_of_selected_values(
            weights=weights,
            total_weight=total_weight,
            value_is_selected=_get_mask_in_region(
                values=values,
                bin_edges=bin_edges,
                region=RegionsRelativeToBounds.ABOVE,
            ),
        ),
    )
    ## return validated PDF object (normalisation is validated in __post_init__)
    return EstimatedPDF(
        bin_centers=bins.bin_centers,
        densities=densities,
        probabilities_outside_bounds=probabilities_outside_bounds,
    )


##
## === ESTIMATE JOINT PDF
##


@dataclass(frozen=True)
class EstimatedJointPDF:
    """
    Joint probability density function estimated by binning row and column values.

    Fields
    ---
    - `row_centers`:
        1D array of bin center positions along the row axis; must be finite.

    - `col_centers`:
        1D array of bin center positions along the column axis; must be finite.

    - `densities`:
        2D array of joint probability densities with shape (num_rows, num_cols);
        must be finite, non-negative, and normalised so the probability inside plus the
        probability outside `row_bounds` and `col_bounds` equals 1.

    - `probabilities_outside_joint_bounds`:
        Probability in each joint region outside `row_bounds` and `col_bounds`; zero in
        every region when not given.
    """

    row_centers: NDArray[Any]
    col_centers: NDArray[Any]
    densities: NDArray[Any]
    probabilities_outside_joint_bounds: ProbabilitiesOutsideJointBounds = (
        _create_zero_probabilities_outside_joint_bounds()
    )

    def __post_init__(
        self,
    ) -> None:
        ## validate the probability outside the bounds
        validate_types.ensure_type(
            param=self.probabilities_outside_joint_bounds,
            valid_types=ProbabilitiesOutsideJointBounds,
            param_name="probabilities_outside_joint_bounds",
        )
        ## validate row centers
        validate_arrays.ensure_1d(
            array=self.row_centers,
            param_name="row_centers",
        )
        validate_arrays.ensure_finite_array(
            array=self.row_centers,
            param_name="row_centers",
        )
        ## validate column centers
        validate_arrays.ensure_1d(
            array=self.col_centers,
            param_name="col_centers",
        )
        validate_arrays.ensure_finite_array(
            array=self.col_centers,
            param_name="col_centers",
        )
        ## validate densities
        validate_arrays.ensure_dims(
            array=self.densities,
            param_name="densities",
            num_dims=2,
        )
        validate_arrays.ensure_finite_array(
            array=self.densities,
            param_name="densities",
        )
        validate_arrays.ensure_nonnegative_array(
            array=self.densities,
            param_name="densities",
        )
        num_rows =self.row_centers.shape[0]
        num_cols = self.col_centers.shape[0]
        validate_arrays.ensure_shape(
            array=self.densities,
            param_name="densities",
            expected_shape=(num_rows, num_cols),
        )
        _ensure_normalised_joint_pdf(
            row_centers=self.row_centers,
            col_centers=self.col_centers,
            densities=self.densities,
            probability_outside_bounds=self.get_probability_outside_bounds(),
        )

    @functools.cached_property
    def row_edges(
        self,
    ) -> NDArray[Any]:
        return _get_bin_edges_from_centers(self.row_centers)

    @functools.cached_property
    def col_edges(
        self,
    ) -> NDArray[Any]:
        return _get_bin_edges_from_centers(self.col_centers)

    @property
    def row_bounds(
        self,
    ) -> bounds_types.StrictlyIncreasingBounds:
        """The outermost row edges."""
        return bounds_types.StrictlyIncreasingBounds(
            lower=float(self.row_edges[0]),
            upper=float(self.row_edges[-1]),
        )

    @property
    def col_bounds(
        self,
    ) -> bounds_types.StrictlyIncreasingBounds:
        """The outermost column edges."""
        return bounds_types.StrictlyIncreasingBounds(
            lower=float(self.col_edges[0]),
            upper=float(self.col_edges[-1]),
        )

    @property
    def num_row_bins(
        self,
    ) -> int:
        return self.row_centers.shape[0]

    @property
    def num_col_bins(
        self,
    ) -> int:
        return self.col_centers.shape[0]

    def get_probability_outside_bounds(
        self,
        *,
        row_region: RegionsRelativeToBounds | None = None,
        col_region: RegionsRelativeToBounds | None = None,
    ) -> float:
        """
        Probability that a row value lies in `row_region` of the row bounds and its paired
        column value lies in `col_region` of the column bounds, counting only pairs outside
        the bounds on at least one axis. A region left as `None` is marginalised over, so
        with neither given this is everything outside the bounds, each pair counted once.
        """
        validate_types.ensure_type(
            param=row_region,
            valid_types=RegionsRelativeToBounds,
            param_name="row_region",
            allow_none=True,
        )
        validate_types.ensure_type(
            param=col_region,
            valid_types=RegionsRelativeToBounds,
            param_name="col_region",
            allow_none=True,
        )
        if (row_region == RegionsRelativeToBounds.INSIDE) and (col_region == RegionsRelativeToBounds.INSIDE):
            raise ValueError("inside both bounds is not outside them; the inside is `densities`.")
        probability_outside_bounds = 0.0
        for _joint_region, _probability in self.probabilities_outside_joint_bounds.probabilities.items():
            row_region_matches = (row_region is None) or (_joint_region.row_region == row_region)
            col_region_matches = (col_region is None) or (_joint_region.col_region == col_region)
            if row_region_matches and col_region_matches:
                probability_outside_bounds += _probability
        return probability_outside_bounds


def estimate_joint_pdf(
    *,
    row_values: NDArray[Any],
    col_values: NDArray[Any],
    weights: NDArray[Any] | None = None,
    row_centers: NDArray[Any] | None = None,
    num_row_bins: int | None = None,
    col_centers: NDArray[Any] | None = None,
    num_col_bins: int | None = None,
    smoothing_length: float | None = None,
    value_tolerance: tolerance_types.Tolerance = tolerance_types.DEFAULT_VALUE_TOLERANCE,
) -> EstimatedJointPDF:
    """
    Estimate the joint probability density function (PDF) of paired `row_values` and `col_values`, weighting each
    pair by `weights` when given.

    When the bins cover only part of the value range, pairs beyond the outermost row or column edges are not
    binned; their probability is recorded and read through `get_probability_outside_bounds`.

    Parameters
    ---
    - `row_values`, `col_values`:
        Finite values of the same length; the pair at each index is one sample of the joint PDF.

    - `weights`:
        Finite and non-negative, one per pair; each pair counts once when `None`.

    - `row_centers`, `num_row_bins`:
        Sorted bin centers to use as given, or the number of equally wide bins, the first starting at the smallest
        row value and the last ending at the largest; give one, not both.

    - `col_centers`, `num_col_bins`:
        As for the rows, along the columns.

    - `smoothing_length`:
        Positive width of the Gaussian smoothing applied to `densities`, in bins; `None` skips it. The smoothed
        densities are rescaled to keep the probability inside the bounds.

    - `value_tolerance`:
        Values equal within it are treated as one value and binned as a delta along that axis; used only along an
        axis without centers. The default is relative only: it absorbs float64 roundoff but shows roundoff around a
        zero mean; set `absolute` in the units of the data to absorb that too, `Tolerance(relative=1e-6)` for data
        stored in float32, or `Tolerance()` to surface every difference when debugging.
    """
    ## validate inputs
    row_values = validate_arrays.as_1d_float64_array(
        array_like=row_values,
        param_name="row_values",
        check_finite=True,
    )
    col_values = validate_arrays.as_1d_float64_array(
        array_like=col_values,
        param_name="col_values",
        check_finite=True,
    )
    validate_arrays.ensure_nonempty_array(
        array=row_values,
        param_name="row_values",
    )
    validate_arrays.ensure_same_shape(
        array_a=row_values,
        array_b=col_values,
        param_name_a="row_values",
        param_name_b="col_values",
    )
    if weights is not None:
        weights = validate_arrays.as_1d_float64_array(
            array_like=weights,
            param_name="weights",
            check_finite=True,
        )
        validate_arrays.ensure_same_shape(
            array_a=row_values,
            array_b=weights,
            param_name_a="row_values",
            param_name_b="weights",
        )
        if numpy.any(weights < 0):
            raise ValueError("`weights` must be non-negative.")
    ## bins along each axis
    row_bins = _get_bins(
        values=row_values,
        bin_centers=row_centers,
        num_bins=num_row_bins,
        value_tolerance=value_tolerance,
        bin_centers_name="row_centers",
        num_bins_name="num_row_bins",
    )
    col_bins = _get_bins(
        values=col_values,
        bin_centers=col_centers,
        num_bins=num_col_bins,
        value_tolerance=value_tolerance,
        bin_centers_name="col_centers",
        num_bins_name="num_col_bins",
    )
    ## bin the weights and convert them to densities
    row_edges = row_bins.bin_edges
    col_edges = col_bins.bin_edges
    row_widths = numpy.diff(row_edges)
    col_widths = numpy.diff(col_edges)
    bin_areas = numpy.outer(row_widths, col_widths)
    if weights is None:
        weights = numpy.ones_like(col_values)
    total_weight = float(
        numpy.sum(
            weights,
            dtype=numpy.float64,
        ),
    )
    if total_weight <= 0:
        raise ValueError("`weights` sum to zero.")
    ## values inside both bounds are binned
    value_is_inside_bounds = _get_mask_in_joint_region(
        row_values=row_values,
        col_values=col_values,
        row_edges=row_edges,
        col_edges=col_edges,
        joint_region=RegionRelativeToJointBounds(
            row_region=RegionsRelativeToBounds.INSIDE,
            col_region=RegionsRelativeToBounds.INSIDE,
        ),
    )
    row_indices = _get_bin_indices(
        values=row_values[value_is_inside_bounds],
        bin_edges=row_edges,
    )
    col_indices = _get_bin_indices(
        values=col_values[value_is_inside_bounds],
        bin_edges=col_edges,
    )
    bin_weights = numpy.zeros(
        (
            len(row_bins.bin_centers),
            len(col_bins.bin_centers),
        ),
        dtype=numpy.float64,
    )
    numpy.add.at(
        bin_weights,
        (row_indices, col_indices),
        weights[value_is_inside_bounds],
    )
    if not numpy.any(bin_weights > 0):
        raise ValueError("none of the values fell into any bins.")
    densities = bin_weights / (total_weight * bin_areas)
    ## optional smoothing, re-normalised to the probability inside the bounds
    if smoothing_length is not None:
        validate_types.ensure_finite_float(
            param=smoothing_length,
            param_name="smoothing_length",
            allow_none=False,
            require_positive=True,
            allow_zero=False,
        )
        densities = smooth_2d_arrays.smooth_2d_array(
            densities,
            sigma=smoothing_length,
        )
        smoothed_probability_inside_bounds = float(
            numpy.sum(
                densities * bin_areas,
                dtype=numpy.float64,
            ),
        )
        probability_inside_bounds = _compute_probability_of_selected_values(
            weights=weights,
            total_weight=total_weight,
            value_is_selected=value_is_inside_bounds,
        )
        if smoothed_probability_inside_bounds > 0:
            densities *= probability_inside_bounds / smoothed_probability_inside_bounds
    ## values outside the bounds are recorded by the probability in each joint region
    probabilities_outside_joint_bounds = ProbabilitiesOutsideJointBounds(
        probabilities={
            _joint_region:
            _compute_probability_of_selected_values(
                weights=weights,
                total_weight=total_weight,
                value_is_selected=_get_mask_in_joint_region(
                    row_values=row_values,
                    col_values=col_values,
                    row_edges=row_edges,
                    col_edges=col_edges,
                    joint_region=_joint_region,
                ),
            )
            for _joint_region in RegionRelativeToJointBounds.get_regions_outside_bounds()
        },
    )
    ## return validated joint PDF object (normalisation checked in __post_init__)
    return EstimatedJointPDF(
        row_centers=row_bins.bin_centers,
        col_centers=col_bins.bin_centers,
        densities=densities,
        probabilities_outside_joint_bounds=probabilities_outside_joint_bounds,
    )


## } MODULE
