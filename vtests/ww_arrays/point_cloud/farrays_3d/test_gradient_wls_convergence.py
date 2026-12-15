## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path
from typing import Any

## third-party
import numpy

## personal
from huginn import manage_log

## local
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_data import fit_series, series_types
from jormi.ww_plots import manage_figure, style_figure
from jormi.ww_types import bounds_types, box_positions

##
## === HELPER FUNCTIONS
##


def evaluate_curved_sarray(
    positions: numpy.ndarray[Any, numpy.dtype[Any]],
) -> numpy.ndarray[Any, numpy.dtype[Any]]:
    """f(x, y, z) = sin(x) + cos(y) + 0.5 z^2; a smooth, genuinely curved field."""
    x_values, y_values, z_values = positions[:, 0], positions[:, 1], positions[:, 2]
    return numpy.sin(x_values) + numpy.cos(y_values) + 0.5 * z_values**2


def evaluate_exact_gradient(
    positions: numpy.ndarray[Any, numpy.dtype[Any]],
) -> numpy.ndarray[Any, numpy.dtype[Any]]:
    x_values, y_values, z_values = positions[:, 0], positions[:, 1], positions[:, 2]
    return numpy.stack(
        [numpy.cos(x_values), -numpy.sin(y_values), z_values],
        axis=1,
    )


def compute_typical_spacing(
    *,
    num_points: int,
    domain_volume: float,
) -> float:
    """Characteristic point spacing `\\tilde{\\Delta x} ~ (V / N)^(1/3)` for N points scattered in volume V."""
    return float((domain_volume / num_points)**(1.0 / 3.0))


def plot_convergence(
    *,
    panel: manage_figure.Panel,
    typical_spacings: numpy.ndarray[Any, numpy.dtype[Any]],
    rms_errors: numpy.ndarray[Any, numpy.dtype[Any]],
) -> fit_series.FitStatistic:
    ## resolution increases rightward, matching `test_finite_difference_convergence.py`'s
    ## `inverse_dx_values` convention, rather than plotting spacing directly
    inverse_spacings = 1.0 / typical_spacings
    ## fit log(e) = slope * log(mean_dx) + const; slope > 0 means error shrinks as mean_dx shrinks
    log_series = series_types.GaussianSeries(
        x_values=numpy.log(typical_spacings),
        y_values=numpy.log(rms_errors),
    )
    fit = fit_series.fit_line(log_series)
    fitted_slope = fit.slope
    fitted_errors = numpy.exp(fit.evaluate_fit(log_series.x_values))
    panel.plot(
        inverse_spacings,
        rms_errors,
        marker="o",
        ls="",
        color="black",
        label="measured",
    )
    panel.plot(
        inverse_spacings,
        fitted_errors,
        ls="--",
        color="black",
        label=rf"$e \sim O(\tilde{{\Delta x}}^{{{fitted_slope.value:.2f} \pm {fitted_slope.sigma:.2f}}})$",
    )
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_xlabel(r"$1/\tilde{\Delta x} \sim (N_{\rm points} / V)^{1/3}$")
    panel.set_ylabel(r"$e \equiv {\rm RMS}\,|\nabla f - \nabla f^*|$")
    panel.legend(loc=box_positions.MPLPositions.Anchor.Corner.TopRight.value)
    return fitted_slope


##
## === NUMERICAL CONVERGENCE TEST
##


class TestGradientWLSConvergence:
    """
    WLS fits a local linear model, so it recovers a linear field exactly regardless of
    resolution (covered by the utest); a genuinely curved field is needed to see the
    approximation actually improve as point density increases. Points are scattered
    over a domain larger than the region where error is measured, so cells near the
    scored region have a full, unbiased neighbour stencil rather than a one-sided one.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.full_half_width: float = 4.0
        self.scored_half_width: float = 2.0
        self.k_neighbors: int = 20
        self.num_points_to_test: list[int] = [2_000, 4_000, 8_000, 16_000, 32_000, 64_000]
        ## pass criterion: fitted convergence order must fall within these bounds;
        ## below the lower bound is no real convergence, above the upper suggests an overfit not real convergence
        self.convergence_order_bounds: tuple[float, float] = (0.3, 3.0)

    def run(
        self,
    ) -> None:
        figure, panel = manage_figure.create_figure(
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(width_fraction=0.6),
            ),
        )
        typical_spacings, rms_errors = self._measure_convergence()
        fitted_slope = plot_convergence(
            panel=panel,
            typical_spacings=typical_spacings,
            rms_errors=rms_errors,
        )
        file_path = Path(__file__).parent / "gradient_wls_convergence.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=file_path,
        )
        lower_bound, upper_bound = self.convergence_order_bounds
        converged = bool(lower_bound < fitted_slope.value < upper_bound)
        assert converged, (
            f"WLS gradient reconstruction did not converge as point density increased;"
            f" fitted order={fitted_slope.value:.2f} +/- {fitted_slope.sigma:.2f}."
        )
        manage_log.log_outcome(
            "Gradient WLS convergence: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={"fitted order": f"{fitted_slope.value:.2f} +/- {fitted_slope.sigma:.2f}"},
        )

    def _measure_convergence(
        self,
    ) -> tuple[numpy.ndarray[Any, numpy.dtype[Any]], numpy.ndarray[Any, numpy.dtype[Any]]]:
        rng = numpy.random.default_rng(seed=self.seed)
        domain_volume = (2.0 * self.full_half_width)**3
        axis_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-self.full_half_width,
            upper=self.full_half_width,
        )
        domain_bounds = (axis_bounds, axis_bounds, axis_bounds)
        typical_spacings: list[float] = []
        rms_errors: list[float] = []
        for num_points in self.num_points_to_test:
            positions = rng.uniform(
                -self.full_half_width,
                self.full_half_width,
                size=(num_points, 3),
            )
            values = evaluate_curved_sarray(positions)
            ## the helpers here work cells first; the operator takes and returns components first
            gradient = farray_operators.compute_sarray_grad(
                values,
                positions=positions.T,
                periodicity=(False, False, False),
                domain_bounds=domain_bounds,
                k_neighbors=self.k_neighbors,
            ).T
            ## score only points well inside the domain, so every scored point has a
            ## full, unbiased neighbour stencil rather than a one-sided one at the boundary
            scored_mask = numpy.all(
                numpy.abs(positions) < self.scored_half_width,
                axis=1,
            )
            exact_gradient = evaluate_exact_gradient(positions[scored_mask])
            rms_error = float(
                numpy.sqrt(
                    numpy.mean(
                        numpy.sum(
                            (gradient[scored_mask] - exact_gradient)**2,
                            axis=1,
                        ),
                    ),
                ),
            )
            typical_spacings.append(
                compute_typical_spacing(
                    num_points=num_points,
                    domain_volume=domain_volume,
                ),
            )
            rms_errors.append(rms_error)
        return numpy.array(typical_spacings), numpy.array(rms_errors)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestGradientWLSConvergence()
    test.run()

## } V-TEST
