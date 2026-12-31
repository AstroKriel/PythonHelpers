## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal (remote)
from huginn import manage_log
from saga import manage_figure, style_figure

## local
from jormi import ww_lists
from jormi.ww_data import fit_series, series_types

##
## === MODEL FUNCTION
##


def compute_decaying_wave(
    x_values: NDArray[Any],
    amplitude: float,
    decay_rate: float,
    wavenumber: float,
) -> NDArray[Any]:
    return amplitude * numpy.exp(-decay_rate * x_values) * numpy.cos(wavenumber * x_values)


##
## === HELPER FUNCTIONS
##


def plot_fit(
    *,
    panel: manage_figure.Panel,
    gaussian_series: series_types.GaussianSeries,
    fit_summary: fit_series.FitSummary,
    true_params: dict[str, float],
) -> None:
    x_curve_values = numpy.linspace(
        gaussian_series.x_bounds.lower,
        gaussian_series.x_bounds.upper,
        500,
    )
    fitted_curve_values = fit_summary.evaluate_fit(x_curve_values)
    true_curve_values = compute_decaying_wave(x_curve_values, **true_params)
    panel.errorbar(
        gaussian_series.x_values,
        gaussian_series.y_values,
        yerr=gaussian_series.y_sigmas,
        fmt="o",
        ms=3.0,
        color="black",
        label="noisy samples",
    )
    panel.plot(
        x_curve_values,
        fitted_curve_values,
        color="red",
        label="fitted",
    )
    panel.plot(
        x_curve_values,
        true_curve_values,
        color="royalblue",
        linestyle="--",
        label="true",
    )
    panel.set_ylabel(r"$f(x) = a\, e^{-b x} \cos(k x)$")
    panel.tick_params(labelbottom=False)
    panel.legend(loc="upper right")


def plot_scaled_residuals(
    *,
    panel: manage_figure.Panel,
    gaussian_series: series_types.GaussianSeries,
    scaled_residuals: NDArray[Any],
) -> None:
    panel.axhspan(
        ymin=-1.0,
        ymax=1.0,
        color="black",
        alpha=0.15,
        linewidth=0.0,
    )
    panel.axhline(
        y=0.0,
        color="red",
    )
    panel.plot(
        gaussian_series.x_values,
        scaled_residuals,
        marker="o",
        ms=3.0,
        ls="",
        color="black",
    )
    panel.set_xlabel(r"$x$")
    panel.set_ylabel(r"(sample $-$ fitted) / $\sigma$")


##
## === MODEL FIT TEST
##


class TestModelFit:
    """
    Fit a decaying wave, which is not linear in its parameters, to noisy samples of one.

    Each parameter must lie within `sigma_tol` of its reported uncertainty from the true value, and the residuals must
    scatter by as much as the noise.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_points: int = 60
        self.noise_sigma: float = 0.15
        ## true and starting values of the model parameters
        self.true_params: dict[str, float] = {
            "amplitude": 2.0,
            "decay_rate": 0.3,
            "wavenumber": 3.0,
        }
        self.param_guesses: dict[str, float] = {
            "amplitude": 1.0,
            "decay_rate": 0.1,
            "wavenumber": 2.7,
        }
        ## pass criteria
        self.sigma_tol: float = 3.0
        self.scatter_tol: float = 0.3

    def run(
        self,
    ) -> None:
        gaussian_series = self._generate_gaussian_series()
        decaying_wave_model = fit_series.Model(
            model_name="decaying_wave",
            model_fn=compute_decaying_wave,
            param_names=("amplitude", "decay_rate", "wavenumber"),
        )
        fit_summary = fit_series.fit_model(
            gaussian_series=gaussian_series,
            model=decaying_wave_model,
            param_guesses=self.param_guesses,
        )
        scaled_residuals = fit_summary.residual_array / self.noise_sigma
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=2,
            num_panel_cols=1,
            share_x_axis=True,
        )
        plot_fit(
            panel=panel_grid[0, 0],
            gaussian_series=gaussian_series,
            fit_summary=fit_summary,
            true_params=self.true_params,
        )
        plot_scaled_residuals(
            panel=panel_grid[1, 0],
            gaussian_series=gaussian_series,
            scaled_residuals=scaled_residuals,
        )
        ## save before asserting, so a fail stays inspectable
        figure_path = Path(__file__).parent / "model_fit.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        failed_checks = self._find_failed_params(fit_summary)
        residual_scatter = float(numpy.sqrt(numpy.sum(scaled_residuals**2) / fit_summary.degrees_of_freedom))
        manage_log.log_note(f"residuals scatter by {residual_scatter:.2f} of the noise")
        if abs(residual_scatter - 1.0) > self.scatter_tol:
            failed_checks.append("residual scatter")
        assert not failed_checks, f"test failed for: {ww_lists.format_list_as_string(elems=failed_checks)}."
        manage_log.log_outcome(
            "Model fit: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _generate_gaussian_series(
        self,
    ) -> series_types.GaussianSeries:
        random_generator = numpy.random.default_rng(seed=self.seed)
        x_values = numpy.linspace(0.0, 8.0, self.num_points)
        y_noise = random_generator.normal(
            scale=self.noise_sigma,
            size=self.num_points,
        )
        true_y_values = compute_decaying_wave(x_values, **self.true_params)
        y_sigmas = numpy.full(self.num_points, self.noise_sigma)
        return series_types.GaussianSeries(
            x_values=x_values,
            y_values=true_y_values + y_noise,
            y_sigmas=y_sigmas,
        )

    def _find_failed_params(
        self,
        fit_summary: fit_series.FitSummary,
    ) -> list[str]:
        failed_params: list[str] = []
        for param_name, true_value in self.true_params.items():
            fit_stat = fit_summary.get_param(param_name)
            assert fit_stat.sigma is not None
            manage_log.log_note(
                f"{param_name}: true = {true_value}, fitted = {fit_stat.value:.4f} +/- {fit_stat.sigma:.4f}",
            )
            param_error = abs(fit_stat.value - true_value)
            if param_error > self.sigma_tol * fit_stat.sigma:
                failed_params.append(param_name)
        return failed_params


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestModelFit()
    test.run()

## } V-TEST
