## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable

## third-party
import numpy
from numpy.typing import NDArray
from scipy.optimize import curve_fit as scipy_curve_fit

## personal (remote)
from huginn import manage_log

## local
from jormi.ww_arrays import compute_norms
from jormi.ww_data.series_types import GaussianSeries
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_arrays, validate_types

##
## === UTILITY FUNCTIONS
##


def compute_linear_intercept(
    *,
    slope: float,
    x_ref: float,
    y_ref: float,
) -> float:
    """
    Compute the y-intercept (b) for a line y = slope * x + b
    passing through a reference point (x_ref, y_ref).
    """
    validate_types.ensure_finite_float(
        param=slope,
        param_name="slope",
    )
    validate_types.ensure_finite_float(
        param=x_ref,
        param_name="x_ref",
    )
    validate_types.ensure_finite_float(
        param=y_ref,
        param_name="y_ref",
    )
    return y_ref - slope * x_ref


def compute_powerlaw_amplitude(
    *,
    exponent: float,
    x_ref: float,
    y_ref: float,
) -> float:
    """
    Compute the amplitude `A` of a power law:
        `y = A * x^exponent`
    given a reference point `(x_ref, y_ref)`.
    """
    validate_types.ensure_finite_float(
        param=exponent,
        param_name="exponent",
    )
    validate_types.ensure_finite_float(
        param=x_ref,
        param_name="x_ref",
    )
    validate_types.ensure_finite_float(
        param=y_ref,
        param_name="y_ref",
    )
    if x_ref == 0.0:
        raise ValueError("`x_ref` must be nonzero.")
    if (x_ref < 0.0) and not float(exponent).is_integer():
        raise ValueError(f"`x_ref` must be positive for non-integer `exponent`; got `exponent={exponent}`.")
    return y_ref / x_ref**exponent


def compute_line_angle_deg(
    *,
    slope: float,
    x_bounds: bounds_types.StrictlyIncreasingBounds,
    y_bounds: bounds_types.StrictlyIncreasingBounds,
    aspect_ratio: float = 1.0,
) -> float:
    """
    Compute the apparent angle (in degrees) of a line with a particular slope
    when plotted in a rectangular domain stretched to have a particular aspect ratio.
    """
    ## validate scalars
    validate_types.ensure_finite_float(
        param=slope,
        param_name="slope",
    )
    validate_types.ensure_finite_float(
        param=aspect_ratio,
        param_name="aspect_ratio",
    )
    if aspect_ratio <= 0.0:
        raise ValueError("`aspect_ratio` must be positive.")
    ## validate bounds
    validate_types.ensure_type(
        param=x_bounds,
        valid_types=bounds_types.StrictlyIncreasingBounds,
        param_name="x_bounds",
    )
    validate_types.ensure_type(
        param=y_bounds,
        valid_types=bounds_types.StrictlyIncreasingBounds,
        param_name="y_bounds",
    )
    ## compute angle
    data_aspect_ratio = (x_bounds.upper - x_bounds.lower) / (y_bounds.upper - y_bounds.lower)
    scale_y = data_aspect_ratio / aspect_ratio
    angle_rad = numpy.arctan2(slope * scale_y, 1.0)
    angle_deg = angle_rad * 180 / numpy.pi
    return angle_deg


##
## === FIT STATISTIC CLASS
##


@dataclass(frozen=True)
class FitStatistic:
    """Fitted value and optional uncertainty for a single model parameter."""

    param_name: str
    value: float
    sigma: float | None = None


##
## === MODEL CLASS
##


@dataclass(frozen=True)
class Model:
    """A named model: function, parameter names, and an index lookup helper."""

    model_name: str
    model_fn: Callable[..., NDArray[Any]]
    param_names: tuple[str, ...]

    def index_of(
        self,
        param_name: str,
    ) -> int:
        return self.param_names.index(param_name)

    def create_fit_stats(
        self,
        *,
        values_vector: list[Any] | NDArray[Any],
        sigmas_vector: list[Any] | NDArray[Any] | None = None,
    ) -> dict[str, FitStatistic]:
        values_array = validate_arrays.as_1d_float64_array(
            array_like=values_vector,
            check_finite=True,
        )
        if values_array.size != len(self.param_names):
            raise ValueError("`values_vector` length does not match `param_names`.")
        sigmas_array = None
        if sigmas_vector is not None:
            sigmas_array = validate_arrays.as_1d_float64_array(
                array_like=sigmas_vector,
                check_finite=False,
            )
            validate_arrays.ensure_same_shape(
                array_a=values_array,
                array_b=sigmas_array,
            )
        fit_stats: dict[str, FitStatistic] = {}
        for param_index, param_name in enumerate(self.param_names):
            value = float(values_array[param_index])
            sigma = None
            if sigmas_array is not None:
                sigma_value = sigmas_array[param_index]
                if numpy.isfinite(sigma_value):
                    sigma = float(sigma_value)
                else:
                    sigma = None
            fit_stats[param_name] = FitStatistic(
                param_name=param_name,
                value=value,
                sigma=sigma,
            )
        return fit_stats


##
## === FIT SUMMARY CLASS
##


@dataclass(frozen=True)
class FitSummary:
    """
    Complete result of a curve-fit: model, per-parameter statistics, and residuals.

    Fields
    ---
    - `model`:
        The fitted model (name, parameter names, model function).

    - `fit_stats`:
        Mapping from parameter name to its `FitStatistic` (value + optional sigma).

    - `residual_array`:
        1D array of (y_data - y_fit) residuals; length must equal `num_points`.

    - `num_points`:
        Number of data points used in the fit.

    - `x_bounds`:
        Smallest and largest x data used in the fit.

    - `y_bounds`:
        Smallest and largest y data used in the fit.
    """

    model: Model
    fit_stats: dict[str, FitStatistic]
    residual_array: NDArray[Any]
    num_points: int
    x_bounds: bounds_types.StrictlyIncreasingBounds
    y_bounds: bounds_types.StrictlyIncreasingBounds

    def __post_init__(
        self,
    ):
        ## validate the data bounds
        validate_types.ensure_type(
            param=self.x_bounds,
            valid_types=bounds_types.StrictlyIncreasingBounds,
            param_name="x_bounds",
        )
        validate_types.ensure_type(
            param=self.y_bounds,
            valid_types=bounds_types.StrictlyIncreasingBounds,
            param_name="y_bounds",
        )
        ## validate that all fitted parameters have recorded fit statistics
        validate_types.ensure_dict_has_keys(
            self.fit_stats,
            required_keys=set(self.model.param_names),
            param_name="fit_stats",
        )
        ## validate the residual summary against the fit size
        validate_arrays.ensure_array(self.residual_array)
        validate_arrays.ensure_1d(self.residual_array)
        validate_arrays.ensure_finite_array(self.residual_array)
        if self.residual_array.size != self.num_points:
            raise ValueError("`num_points` must equal the length of `residual_array`.")

    @cached_property
    def sum_squared_residual(
        self,
    ) -> float:
        return float(
            numpy.sum(
                numpy.square(
                    self.residual_array,
                ),
            ),
        )

    @cached_property
    def rms_error(
        self,
    ) -> float:
        return compute_norms.compute_rms(self.residual_array)

    def get_param_values(
        self,
    ) -> list[float]:
        return [self.fit_stats[param_name].value for param_name in self.model.param_names]

    def get_param(
        self,
        param_name: str,
    ) -> FitStatistic:
        return self.fit_stats[param_name]

    @cached_property
    def degrees_of_freedom(
        self,
    ) -> int:
        return self.num_points - len(self.model.param_names)

    def evaluate_fit(
        self,
        x_values: list[Any] | NDArray[Any],
    ) -> NDArray[Any]:
        x_data_array = validate_arrays.as_1d_float64_array(
            array_like=x_values,
            check_finite=True,
        )
        return self.model.model_fn(x_data_array, *self.get_param_values())


##
## === LINEAR FIT SUMMARY CLASS
##


class LinearFitSummary(FitSummary):
    """FitSummary subclass for linear models, exposing slope and intercept directly."""

    def __post_init__(
        self,
    ):
        super().__post_init__()
        ## validate the linear-model parameter set
        validate_types.ensure_dict_has_keys(
            self.fit_stats,
            required_keys={"slope", "intercept"},
            param_name="fit_stats",
        )

    @property
    def slope(
        self,
    ) -> FitStatistic:
        return self.fit_stats["slope"]

    @property
    def intercept(
        self,
    ) -> FitStatistic:
        return self.fit_stats["intercept"]


##
## === MODEL FUNCTIONS
##


def _linear_model_fn(
    *,
    x: NDArray[Any],
    intercept: float,
    slope: float,
) -> NDArray[Any]:
    return intercept + slope * x


def _fixed_slope_model_fn(
    *,
    x: NDArray[Any],
    intercept: float,
    _fixed_slope: float,
) -> NDArray[Any]:
    return intercept + _fixed_slope * x


def _linear_model_fn_curve_fit(
    x: NDArray[Any],
    intercept: float,
    slope: float,
) -> NDArray[Any]:
    return _linear_model_fn(
        x=x,
        intercept=intercept,
        slope=slope,
    )


def _fixed_slope_model_fn_curve_fit(
    x: NDArray[Any],
    intercept: float,
    _fixed_slope: float,
) -> NDArray[Any]:
    return _fixed_slope_model_fn(
        x=x,
        intercept=intercept,
        _fixed_slope=_fixed_slope,
    )


##
## === FIT FUNCTIONS
##


def fit_line(
    gaussian_series: GaussianSeries,
) -> LinearFitSummary:
    """Fit a line to a 1D `gaussian_series` using least squares."""
    validate_types.ensure_type(
        param=gaussian_series,
        valid_types=GaussianSeries,
        param_name="gaussian_series",
    )
    if gaussian_series.num_points < 3:
        raise ValueError("need at least 3 points to fit a line.")
    linear_model = Model(
        model_name="linear",
        param_names=("intercept", "slope"),
        model_fn=_linear_model_fn_curve_fit,
    )
    if gaussian_series.x_sigmas is not None:
        manage_log.log_note(
            "SciPy `curve_fit` does not account for `x_sigmas` (it is ignored); "
            "only `y_sigmas` is supported in the standard least-squares formalism.",
        )
    try:
        fitted_vector, covariance_matrix = scipy_curve_fit(
            f=linear_model.model_fn,
            xdata=gaussian_series.x_values,
            ydata=gaussian_series.y_values,
            sigma=gaussian_series.y_sigmas,
            absolute_sigma=gaussian_series.y_sigmas is not None,
        )
    except RuntimeError as err:
        raise RuntimeError("fit failed to converge.") from err
    diag_array = numpy.diag(covariance_matrix)
    if numpy.isfinite(diag_array).all():
        sigmas_vector = numpy.sqrt(diag_array)
    else:
        sigmas_vector = None
    fit_stats = linear_model.create_fit_stats(
        values_vector=fitted_vector,
        sigmas_vector=sigmas_vector,  # uncertainties can be ill-conditioned
    )
    residual_array = gaussian_series.y_values - linear_model.model_fn(
        x=gaussian_series.x_values,
        intercept=fitted_vector[0],
        slope=fitted_vector[1],
    )
    return LinearFitSummary(
        model=linear_model,
        fit_stats=fit_stats,
        residual_array=residual_array,
        num_points=gaussian_series.num_points,
        x_bounds=gaussian_series.x_bounds,
        y_bounds=gaussian_series.y_bounds,
    )


def fit_line_with_fixed_slope(
    *,
    gaussian_series: GaussianSeries,
    fixed_slope: int | float,
) -> LinearFitSummary:
    """Fit a line with a fixed slope to a 1D gaussian_series."""
    validate_types.ensure_type(
        param=gaussian_series,
        valid_types=GaussianSeries,
        param_name="gaussian_series",
    )
    validate_types.ensure_finite_scalar(
        param=fixed_slope,
        param_name="fixed_slope",
    )
    if gaussian_series.num_points < 2:
        raise ValueError("need at least 2 points to estimate intercept.")
    fixed_slope_model = Model(
        model_name="linear_fixed_slope",
        param_names=("intercept", "slope"),
        model_fn=_fixed_slope_model_fn_curve_fit,
    )
    weight_array = gaussian_series.y_weights()
    uses_absolute_sigma = gaussian_series.y_sigmas is not None
    if gaussian_series.x_sigmas is not None:
        manage_log.log_note(
            "`x_sigmas` is not used in the fixed-slope estimator; "
            "only `y_sigmas` contributes to weighting.",
        )
    ## weighted intercept
    x_values = gaussian_series.x_values
    y_values = gaussian_series.y_values
    weight_sum = float(
        numpy.sum(
            weight_array,
        ),
    )
    y_minus_mx_array = y_values - fixed_slope * x_values
    intercept_value = float(numpy.sum(weight_array * y_minus_mx_array) / weight_sum)
    ## residuals
    residual_array = y_values - (intercept_value + fixed_slope * x_values)
    ## intercept uncertainty
    if uses_absolute_sigma:
        sigma_sq = 1.0
    else:
        num_dof = gaussian_series.num_points - 1
        ssr_value = float(
            numpy.sum(
                weight_array * numpy.square(residual_array),
            ),
        )
        sigma_sq = ssr_value / num_dof
    intercept_std = float(
        numpy.sqrt(
            sigma_sq / weight_sum,
        ),
    )
    fitted_vector = numpy.array([intercept_value, fixed_slope], dtype=float)
    sigmas_vector = numpy.array([intercept_std, numpy.nan], dtype=float)
    fit_stats = fixed_slope_model.create_fit_stats(
        values_vector=fitted_vector,
        sigmas_vector=sigmas_vector,
    )
    return LinearFitSummary(
        model=fixed_slope_model,
        fit_stats=fit_stats,
        residual_array=residual_array,
        num_points=gaussian_series.num_points,
        x_bounds=gaussian_series.x_bounds,
        y_bounds=gaussian_series.y_bounds,
    )


## } MODULE
