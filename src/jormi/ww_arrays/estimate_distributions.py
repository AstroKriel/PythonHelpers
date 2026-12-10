## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import functools
from dataclasses import dataclass
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_arrays import guard_nonfinite_values, smooth_2d_arrays
from jormi.ww_validation import validate_arrays, validate_types

##
## === BINNING HELPERS
##


def _create_bins_spanning_full_value_range(
    *,
    values: NDArray[Any],
    num_bins: int,
) -> NDArray[Any]:
    """Create uniformly spaced bin centers spanning the full value range."""
    ## validate and canonicalise input values and bin configuration
    values = validate_arrays.as_1d(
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
    return numpy.linspace(start_value, stop_value, num_bins)


def _get_bin_edges_from_centers(
    bin_centers: NDArray[Any],
) -> NDArray[Any]:
    ## validate centers and ordering
    bin_centers = validate_arrays.as_1d(
        array_like=bin_centers,
        param_name="bin_centers",
        check_finite=True,
    )
    if bin_centers.size < 2:
        raise ValueError("`bin_centers` must contain at least two values.")
    if not numpy.all(bin_centers[1:] >= bin_centers[:-1]):
        raise ValueError("`bin_centers` must be sorted in non-decreasing order.")
    ## compute edges assuming centered, contiguous bins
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


##
## === PDF NORMALISATION CHECKS
##


def _ensure_correct_pdf_integral(
    *,
    bin_centers: NDArray[Any],
    densities: NDArray[Any],
    param_name: str = "<EstimatedPDF>",
    relative_tol: float = 1e-6,
    absolute_tol: float = 1e-12,
) -> None:
    ## validate tolerance parameters
    validate_types.ensure_finite_float(
        param=relative_tol,
        param_name="relative_tol",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    validate_types.ensure_finite_float(
        param=absolute_tol,
        param_name="absolute_tol",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    ## compute approximate integral
    bin_edges = _get_bin_edges_from_centers(bin_centers)
    bin_widths = numpy.diff(bin_edges)
    integral = float(
        numpy.sum(
            densities * bin_widths,
            dtype=numpy.float64,
        ),
    )
    ## validate normalisation of the 1D PDF
    validate_types.ensure_finite_float(
        param=integral,
        param_name="integral",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    if not numpy.isclose(
            integral,
            1.0,
            rtol=relative_tol,
            atol=absolute_tol,
    ):
        raise ValueError(f"{param_name} is not normalised: integral={integral}.")


def _ensure_correct_jpdf_integral(
    *,
    row_centers: NDArray[Any],
    col_centers: NDArray[Any],
    densities: NDArray[Any],
    param_name: str = "<EstimatedJPDF>",
    relative_tol: float = 1e-6,
    absolute_tol: float = 1e-12,
) -> None:
    ## validate tolerance parameters
    validate_types.ensure_finite_float(
        param=relative_tol,
        param_name="relative_tol",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    validate_types.ensure_finite_float(
        param=absolute_tol,
        param_name="absolute_tol",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    ## compute approximate integral over 2D bins
    row_edges = _get_bin_edges_from_centers(row_centers)
    col_edges = _get_bin_edges_from_centers(col_centers)
    bin_widths_rows = numpy.diff(row_edges)
    bin_widths_cols = numpy.diff(col_edges)
    bin_areas = numpy.outer(bin_widths_rows, bin_widths_cols)
    integral = float(
        numpy.sum(
            densities * bin_areas,
            dtype=numpy.float64,
        ),
    )
    ## validate normalisation of the 2D JPDF
    validate_types.ensure_finite_float(
        param=integral,
        param_name="integral",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    if not numpy.isclose(
            integral,
            1.0,
            rtol=relative_tol,
            atol=absolute_tol,
    ):
        raise ValueError(f"{param_name} is not normalised: integral={integral}.")


##
## === ESTIMATE 1D PDF
##


@dataclass(frozen=True)
class EstimatedPDF:
    """
    Estimated 1D probability density function from binned data.

    Fields
    ---
    - `bin_centers`:
        1D array of bin center positions; must be finite.

    - `densities`:
        1D array of probability densities at each bin center; must be finite,
        same length as `bin_centers`, and normalised so the integral equals 1.
    """

    bin_centers: NDArray[Any]
    densities: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        ## validate input arrays and shapes
        validate_arrays.ensure_1d(
            array=self.bin_centers,
            param_name="bin_centers",
        )
        validate_arrays.ensure_finite(
            array=self.bin_centers,
            param_name="bin_centers",
        )
        validate_arrays.ensure_1d(
            array=self.densities,
            param_name="densities",
        )
        validate_arrays.ensure_finite(
            array=self.densities,
            param_name="densities",
        )
        validate_arrays.ensure_same_shape(
            array_a=self.bin_centers,
            array_b=self.densities,
            param_name_a="bin_centers",
            param_name_b="densities",
        )
        ## validate that the PDF is correctly normalised
        _ensure_correct_pdf_integral(
            bin_centers=self.bin_centers,
            densities=self.densities,
            param_name="EstimatedPDF",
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
    ) -> tuple[float, float]:
        """Return the lower and upper bounds of the full bin support."""
        return (
            float(self.bin_edges[0]),
            float(self.bin_edges[-1]),
        )

    @property
    def resolution(
        self,
    ) -> int:
        return self.bin_centers.shape[0]


def estimate_pdf(
    *,
    values: NDArray[Any],
    weights: NDArray[Any] | None = None,
    num_bins: int | None = None,
    bin_centers: NDArray[Any] | None = None,
    delta_threshold: float = 1e-5,
) -> EstimatedPDF:
    """Compute a 1D probability density function (PDF) for the provided `values`."""
    ## validate inputs
    values = validate_arrays.as_1d(
        array_like=values,
        param_name="values",
        check_finite=False,
    )
    if weights is not None:
        weights = validate_arrays.as_1d(
            array_like=weights,
            param_name="weights",
            check_finite=False,
        )
        validate_arrays.ensure_same_shape(
            array_a=values,
            array_b=weights,
            param_name_a="values",
            param_name_b="weights",
        )
        mask = numpy.isfinite(values) & numpy.isfinite(weights)
        values = values[mask]
        weights = weights[mask]
        validate_arrays.ensure_nonempty(
            array=values,
            param_name="values[finite]",
        )
        if numpy.any(weights < 0):
            raise ValueError("`weights` must be non-negative.")
    else:
        mask = numpy.isfinite(values)
        values = values[mask]
        validate_arrays.ensure_nonempty(
            array=values,
            param_name="values[finite]",
        )
        weights = None
    ## validate delta-threshold and detect near-delta distributions
    validate_types.ensure_finite_float(
        param=delta_threshold,
        param_name="delta_threshold",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    if numpy.std(values, dtype=numpy.float64) < delta_threshold:
        ## construct an explicit narrow "delta-like" PDF around the mean
        mean_value = float(
            numpy.mean(
                values,
                dtype=numpy.float64,
            ),
        )
        epsilon_width = 1e-4 * (1.0 if mean_value == 0.0 else abs(mean_value))
        bin_centers_delta = numpy.array(
            [
                mean_value - epsilon_width,
                mean_value,
                mean_value + epsilon_width,
            ],
            dtype=numpy.float64,
        )
        bin_edges_delta = numpy.array(
            [
                mean_value - 1.5 * epsilon_width,
                mean_value - 0.5 * epsilon_width,
                mean_value + 0.5 * epsilon_width,
                mean_value + 1.5 * epsilon_width,
            ],
            dtype=numpy.float64,
        )
        bin_widths_delta = numpy.diff(bin_edges_delta)
        bin_counts_delta = numpy.array(
            [0.0, 1.0, 0.0],
            dtype=numpy.float64,
        )
        densities_delta = bin_counts_delta / (
            bin_widths_delta * numpy.sum(
                bin_counts_delta,
                dtype=numpy.float64,
            )
        )
        return EstimatedPDF(
            bin_centers=bin_centers_delta,
            densities=densities_delta,
        )
    if bin_centers is None:
        if num_bins is None:
            raise ValueError("no binning option was provided.")
        bin_centers = _create_bins_spanning_full_value_range(
            values=values,
            num_bins=num_bins,
        ).astype(numpy.float64)
    else:
        bin_centers = validate_arrays.as_1d(
            array_like=bin_centers,
            param_name="bin_centers",
            check_finite=True,
        )
        if not numpy.all(bin_centers[:-1] <= bin_centers[1:]):
            raise ValueError("bin centers must be sorted in ascending order.")
    ## compute binned counts and convert to a normalised PDF
    bin_edges = _get_bin_edges_from_centers(bin_centers).astype(numpy.float64)
    bin_widths = numpy.diff(bin_edges)
    if numpy.any(bin_widths <= 0):
        raise ValueError("all bin widths must be positive.")
    bin_indices = numpy.searchsorted(bin_edges, values, side="right") - 1
    bin_indices = numpy.clip(bin_indices, 0, len(bin_centers) - 1)
    bin_counts = numpy.zeros(len(bin_centers), dtype=numpy.float64)
    if weights is not None:
        numpy.add.at(bin_counts, bin_indices, weights)
        total_counts = float(
            numpy.sum(
                weights,
                dtype=numpy.float64,
            ),
        )
    else:
        numpy.add.at(bin_counts, bin_indices, 1.0)
        total_counts = float(
            numpy.sum(
                bin_counts,
                dtype=numpy.float64,
            ),
        )
    if total_counts <= 0:
        raise ValueError("none of the `values` fell into any bins.")
    densities = bin_counts / (total_counts * bin_widths)
    ## return validated PDF object (normalisation is validated in __post_init__)
    return EstimatedPDF(
        bin_centers=bin_centers,
        densities=densities,
    )


##
## === ESTIMATE 2D JOINT PDF
##


@dataclass(frozen=True)
class EstimatedJPDF:
    """
    Estimated 2D joint probability density function from binned data.

    Fields
    ---
    - `row_centers`:
        1D array of bin center positions along the row (y) axis; must be finite.

    - `col_centers`:
        1D array of bin center positions along the column (x) axis; must be finite.

    - `densities`:
        2D array of joint probability densities with shape (num_rows, num_cols);
        must be finite and normalised so the integral over bin areas equals 1.
    """

    row_centers: NDArray[Any]
    col_centers: NDArray[Any]
    densities: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        ## validate row centers
        validate_arrays.ensure_1d(
            array=self.row_centers,
            param_name="row_centers",
        )
        validate_arrays.ensure_finite(
            array=self.row_centers,
            param_name="row_centers",
        )
        ## validate column centers
        validate_arrays.ensure_1d(
            array=self.col_centers,
            param_name="col_centers",
        )
        validate_arrays.ensure_finite(
            array=self.col_centers,
            param_name="col_centers",
        )
        ## validate densities
        validate_arrays.ensure_dims(
            array=self.densities,
            param_name="densities",
            num_dims=2,
        )
        validate_arrays.ensure_finite(
            array=self.densities,
            param_name="densities",
        )
        num_rows = self.row_centers.shape[0]
        num_cols = self.col_centers.shape[0]
        validate_arrays.ensure_shape(
            array=self.densities,
            param_name="densities",
            expected_shape=(num_rows, num_cols),
        )
        ## validate that the JPDF is correctly normalised
        _ensure_correct_jpdf_integral(
            row_centers=self.row_centers,
            col_centers=self.col_centers,
            densities=self.densities,
            param_name="EstimatedJPDF",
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
    def bounds(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the lower and upper bounds of the full column and row bin support."""
        return (
            (
                float(self.col_edges[0]),
                float(self.col_edges[-1]),
            ),
            (
                float(self.row_edges[0]),
                float(self.row_edges[-1]),
            ),
        )

    @property
    def resolution(
        self,
    ) -> tuple[int, int]:
        return (
            self.row_centers.shape[0],
            self.col_centers.shape[0],
        )


def estimate_jpdf(
    *,
    data_x: NDArray[Any],
    data_y: NDArray[Any],
    data_weights: NDArray[Any] | None = None,
    col_centers: NDArray[Any] | None = None,
    row_centers: NDArray[Any] | None = None,
    num_bins: int | None = None,
    smoothing_length: float | None = None,
) -> EstimatedJPDF:
    """Compute the 2D joint probability density function (JPDF)."""
    ## validate inputs
    data_x = validate_arrays.as_1d(
        array_like=data_x,
        param_name="data_x",
        check_finite=True,
    )
    data_y = validate_arrays.as_1d(
        array_like=data_y,
        param_name="data_y",
        check_finite=True,
    )
    validate_arrays.ensure_same_shape(
        array_a=data_x,
        array_b=data_y,
        param_name_a="data_x",
        param_name_b="data_y",
    )
    if data_weights is not None:
        data_weights = validate_arrays.as_1d(
            array_like=data_weights,
            param_name="data_weights",
            check_finite=True,
        )
        validate_arrays.ensure_same_shape(
            array_a=data_x,
            array_b=data_weights,
            param_name_a="data_x",
            param_name_b="data_weights",
        )
        if numpy.any(data_weights < 0):
            raise ValueError("`data_weights` must be non-negative.")
    else:
        data_weights = None
    ## infer or validate binning configuration in both grid-dimensions
    if (col_centers is None) and (row_centers is None) and (num_bins is None):
        raise ValueError("You did not provide a binning option.")
    if num_bins is None:
        if col_centers is not None:
            num_bins = len(col_centers)
        if row_centers is not None:
            num_bins = len(row_centers)
    assert num_bins is not None
    if col_centers is None:
        col_centers = _create_bins_spanning_full_value_range(
            values=data_x,
            num_bins=num_bins,
        ).astype(numpy.float64)
    else:
        col_centers = validate_arrays.as_1d(
            array_like=col_centers,
            param_name="col_centers",
            check_finite=True,
        )
    if row_centers is None:
        row_centers = _create_bins_spanning_full_value_range(
            values=data_y,
            num_bins=num_bins,
        ).astype(numpy.float64)
    else:
        row_centers = validate_arrays.as_1d(
            array_like=row_centers,
            param_name="row_centers",
            check_finite=True,
        )
    ## compute 2D counts on the grid and convert to a JPDF
    row_edges = _get_bin_edges_from_centers(row_centers).astype(numpy.float64)
    col_edges = _get_bin_edges_from_centers(col_centers).astype(numpy.float64)
    bin_widths_rows = numpy.diff(row_edges)
    bin_widths_cols = numpy.diff(col_edges)
    if numpy.any(bin_widths_rows <= 0) or numpy.any(bin_widths_cols <= 0):
        raise ValueError("all bin widths must be positive.")
    bin_areas = numpy.outer(bin_widths_rows, bin_widths_cols)
    bin_indices_rows = numpy.searchsorted(row_edges, data_y, side="right") - 1
    bin_indices_cols = numpy.searchsorted(col_edges, data_x, side="right") - 1
    bin_indices_rows = numpy.clip(bin_indices_rows, 0, len(row_centers) - 1)
    bin_indices_cols = numpy.clip(bin_indices_cols, 0, len(col_centers) - 1)
    bin_counts = numpy.zeros(
        (
            len(row_centers),
            len(col_centers),
        ),
        dtype=numpy.float64,
    )
    if data_weights is not None:
        numpy.add.at(
            bin_counts,
            (bin_indices_rows, bin_indices_cols),
            data_weights,
        )
    else:
        numpy.add.at(
            bin_counts,
            (bin_indices_rows, bin_indices_cols),
            1.0,
        )
    total_counts = float(
        numpy.sum(
            bin_counts,
            dtype=numpy.float64,
        ),
    )
    estimated_jpdf = (bin_counts / (total_counts * bin_areas) if total_counts > 0 else bin_counts)
    ## optional smoothing and re-normalisation
    if smoothing_length is not None:
        validate_types.ensure_finite_float(
            param=smoothing_length,
            param_name="smoothing_length",
            allow_none=False,
            require_positive=True,
            allow_zero=True,
        )
        estimated_jpdf = smooth_2d_arrays.smooth_2d_array(
            estimated_jpdf,
            sigma=smoothing_length,
        )
        total = float(
            numpy.sum(
                estimated_jpdf * bin_areas,
                dtype=numpy.float64,
            ),
        )
        if total > 0:
            estimated_jpdf /= total
    ## return validated JPDF object (normalisation checked in __post_init__)
    return EstimatedJPDF(
        row_centers=row_centers,
        col_centers=col_centers,
        densities=estimated_jpdf,
    )


## } MODULE
