## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

from typing import Any

## third-party
import numpy

from numpy.typing import NDArray
from scipy.optimize import OptimizeWarning as scipy_OptimizeWarning

## personal
from heimdall import bounds_types

## local
from jormi.ww_data import fit_series, series_types

##
## === HELPER FUNCTIONS
##


def compute_gaussian_values(
    x_values: NDArray[Any],
    amplitude: float,
    center: float,
    width: float,
) -> NDArray[Any]:
    return amplitude * numpy.exp(-0.5 * ((x_values - center) / width)**2)


def compute_constant_value(
    _x_values: NDArray[Any],
    constant: float,
) -> float:
    return constant


def create_gaussian_model() -> fit_series.Model:
    return fit_series.Model(
        model_name="gaussian",
        model_fn=compute_gaussian_values,
        param_names=("amplitude", "center", "width"),
    )


def create_gaussian_shaped_series() -> series_types.GaussianSeries:
    x_values = numpy.linspace(0.0, 10.0, 41)
    y_values = compute_gaussian_values(
        x_values,
        amplitude=3.0,
        center=4.0,
        width=1.5,
    )
    return series_types.GaussianSeries(
        x_values=x_values,
        y_values=y_values,
    )


def create_noisy_line_series(
    *,
    with_y_sigmas: bool,
) -> series_types.GaussianSeries:
    random_generator = numpy.random.default_rng(seed=42)
    x_values = numpy.linspace(0.0, 10.0, 20)
    y_noise = random_generator.normal(size=20)
    if with_y_sigmas:
        y_sigmas = numpy.linspace(0.5, 2.0, 20)
    else:
        y_sigmas = None
    return series_types.GaussianSeries(
        x_values=x_values,
        y_values=2.5 * x_values + 1.0 + y_noise,
        y_sigmas=y_sigmas,
    )


##
## === TEST SUITES
##


class TestComputePowerlawAmplitude(unittest.TestCase):

    def test_accepts_a_small_nonzero_x_ref(
        self,
    ) -> None:
        amplitude = fit_series.compute_powerlaw_amplitude(
            exponent=1.0,
            x_ref=1e-9,
            y_ref=1e-9,
        )
        self.assertAlmostEqual(
            amplitude,
            1.0,
        )

    def test_rejects_a_zero_x_ref(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            fit_series.compute_powerlaw_amplitude(
                exponent=1.0,
                x_ref=0.0,
                y_ref=1.0,
            )

    def test_rejects_a_negative_x_ref_with_a_nearly_integer_exponent(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            fit_series.compute_powerlaw_amplitude(
                exponent=2.0000001,
                x_ref=-2.0,
                y_ref=1.0,
            )

    def test_accepts_a_negative_x_ref_with_an_integer_exponent(
        self,
    ) -> None:
        amplitude = fit_series.compute_powerlaw_amplitude(
            exponent=2.0,
            x_ref=-2.0,
            y_ref=8.0,
        )
        self.assertAlmostEqual(
            amplitude,
            2.0,
        )


class TestComputeLineAngleDeg(unittest.TestCase):

    def test_accepts_a_narrow_domain(
        self,
    ) -> None:
        angle_deg = fit_series.compute_line_angle_deg(
            slope=1.0,
            x_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=1e-9,
            ),
            y_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=1e-9,
            ),
        )
        self.assertAlmostEqual(
            angle_deg,
            45.0,
        )


class TestFitModel(unittest.TestCase):

    def test_recovers_the_params_of_a_nonlinear_model(
        self,
    ) -> None:
        gaussian_series = create_gaussian_shaped_series()
        fit_summary = fit_series.fit_model(
            gaussian_series=gaussian_series,
            model=create_gaussian_model(),
            param_guesses={
                "amplitude": 1.0,
                "center": 5.0,
                "width": 1.0,
            },
        )
        numpy.testing.assert_allclose(
            fit_summary.get_param_values(),
            [3.0, 4.0, 1.5],
            rtol=1e-6,
        )
        numpy.testing.assert_allclose(
            fit_summary.evaluate_fit(gaussian_series.x_values),
            gaussian_series.y_values,
            atol=1e-6,
        )
        self.assertEqual(
            fit_summary.degrees_of_freedom,
            38,
        )

    def test_matches_guesses_to_params_by_name(
        self,
    ) -> None:
        fit_summary = fit_series.fit_model(
            gaussian_series=create_gaussian_shaped_series(),
            model=create_gaussian_model(),
            param_guesses={
                "width": 1.5,
                "center": 4.0,
                "amplitude": 3.0,
            },
        )
        self.assertAlmostEqual(
            fit_summary.get_param("width").value,
            1.5,
        )

    def test_rejects_a_missing_guess(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "width"):
            fit_series.fit_model(
                gaussian_series=create_gaussian_shaped_series(),
                model=create_gaussian_model(),
                param_guesses={
                    "amplitude": 1.0,
                    "center": 5.0,
                },
            )

    def test_rejects_a_guess_for_an_unknown_param(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "offset"):
            fit_series.fit_model(
                gaussian_series=create_gaussian_shaped_series(),
                model=create_gaussian_model(),
                param_guesses={
                    "amplitude": 1.0,
                    "center": 5.0,
                    "width": 1.0,
                    "offset": 0.0,
                },
            )

    def test_rejects_as_many_params_as_points(
        self,
    ) -> None:
        gaussian_series = series_types.GaussianSeries(
            x_values=numpy.array([0.0, 1.0, 2.0]),
            y_values=numpy.array([1.0, 2.0, 1.5]),
        )
        with self.assertRaisesRegex(ValueError, "at least 4 points"):
            fit_series.fit_model(
                gaussian_series=gaussian_series,
                model=create_gaussian_model(),
                param_guesses={
                    "amplitude": 1.0,
                    "center": 1.0,
                    "width": 1.0,
                },
            )

    def test_rejects_guesses_where_the_model_is_undefined(
        self,
    ) -> None:
        with numpy.errstate(
                divide="ignore",
                invalid="ignore",
        ):
            with self.assertRaisesRegex(ValueError, "param_guesses"):
                fit_series.fit_model(
                    gaussian_series=create_gaussian_shaped_series(),
                    model=create_gaussian_model(),
                    param_guesses={
                        "amplitude": 1.0,
                        "center": 5.0,
                        "width": 0.0,
                    },
                )

    def test_rejects_a_model_that_returns_a_single_value(
        self,
    ) -> None:
        constant_model = fit_series.Model(
            model_name="constant",
            model_fn=compute_constant_value,  # pyright: ignore[reportArgumentType]
            param_names=("constant",),
        )
        with self.assertRaisesRegex(ValueError, "one finite value for each x-value"):
            fit_series.fit_model(
                gaussian_series=create_gaussian_shaped_series(),
                model=constant_model,
                param_guesses={"constant": 1.0},
            )

    def test_rejects_guesses_too_far_away_to_determine_the_params(
        self,
    ) -> None:
        with self.assertWarns(scipy_OptimizeWarning):
            with self.assertRaisesRegex(ValueError, "does not determine every parameter"):
                fit_series.fit_model(
                    gaussian_series=create_gaussian_shaped_series(),
                    model=create_gaussian_model(),
                    param_guesses={
                        "amplitude": 1.0,
                        "center": 500.0,
                        "width": 1.0,
                    },
                )


class TestFitLine(unittest.TestCase):

    def _ensure_matches_exact_solution(
        self,
        *,
        gaussian_series: series_types.GaussianSeries,
        has_known_sigmas: bool,
    ) -> None:
        """Compare with the closed-form solution of weighted linear least squares."""
        design_matrix = numpy.column_stack(
            [
                numpy.ones(gaussian_series.num_points),
                gaussian_series.x_values,
            ],
        )
        weights = gaussian_series.y_weights()
        covariance_matrix = numpy.linalg.inv(design_matrix.T @ (weights[:, None] * design_matrix))
        expected_values = covariance_matrix @ design_matrix.T @ (weights * gaussian_series.y_values)
        residuals = gaussian_series.y_values - design_matrix @ expected_values
        if not has_known_sigmas:
            covariance_matrix *= numpy.sum(residuals**2) / (gaussian_series.num_points - 2)
        expected_sigmas = numpy.sqrt(numpy.diag(covariance_matrix))
        fit_summary = fit_series.fit_line(gaussian_series)
        numpy.testing.assert_allclose(
            [fit_summary.intercept.value, fit_summary.slope.value],
            expected_values,
            rtol=1e-6,
        )
        numpy.testing.assert_allclose(
            numpy.array([fit_summary.intercept.sigma, fit_summary.slope.sigma], dtype=float),
            expected_sigmas,
            rtol=1e-5,
        )
        numpy.testing.assert_allclose(
            fit_summary.residual_array,
            residuals,
            atol=1e-6,
        )

    def test_matches_the_exact_solution_with_y_sigmas(
        self,
    ) -> None:
        self._ensure_matches_exact_solution(
            gaussian_series=create_noisy_line_series(with_y_sigmas=True),
            has_known_sigmas=True,
        )

    def test_matches_the_exact_solution_without_y_sigmas(
        self,
    ) -> None:
        self._ensure_matches_exact_solution(
            gaussian_series=create_noisy_line_series(with_y_sigmas=False),
            has_known_sigmas=False,
        )


## } U-TEST
