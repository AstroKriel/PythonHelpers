## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_data import interpolate_series, series_types
from jormi.ww_validation import validate_tolerances

##
## === TEST SUITES
##


class TestDataSeries_ValueTolerance(unittest.TestCase):

    def test_accepts_a_small_spread_at_a_small_scale(
        self,
    ) -> None:
        series_types.DataSeries(
            x_values=numpy.array([1e-12, 2e-12, 3e-12]),
            y_values=numpy.array([1.0, 2.0, 3.0]),
        )

    def test_rejects_constant_values(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            series_types.DataSeries(
                x_values=numpy.array([1.0, 2.0, 3.0]),
                y_values=numpy.full(3, 5.0),
            )

    def test_rejects_a_spread_within_the_given_tolerance(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            series_types.DataSeries(
                x_values=numpy.array([1.0, 2.0, 3.0]),
                y_values=numpy.array([5.0, 5.001, 5.002]),
                value_tolerance=validate_tolerances.Tolerance(relative=1e-3),
            )

    def test_zero_tolerance_accepts_any_spread(
        self,
    ) -> None:
        series_types.DataSeries(
            x_values=numpy.array([1.0, 2.0, 3.0]),
            y_values=numpy.array([5.0, numpy.nextafter(5.0, 6.0), 5.0]),
            value_tolerance=validate_tolerances.Tolerance(),
        )

    def test_rejects_a_tolerance_of_the_wrong_type(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            series_types.DataSeries(
                x_values=numpy.array([1.0, 2.0, 3.0]),
                y_values=numpy.array([1.0, 2.0, 3.0]),
                value_tolerance=1e-9,  # pyright: ignore[reportArgumentType]
            )

    def test_gaussian_series_takes_its_sigmas_by_position(
        self,
    ) -> None:
        x_sigmas = numpy.array([0.1, 0.1, 0.1])
        y_sigmas = numpy.array([0.2, 0.2, 0.2])
        gaussian_series = series_types.GaussianSeries(
            numpy.array([1.0, 2.0, 3.0]),
            numpy.array([1.0, 2.0, 3.0]),
            x_sigmas,
            y_sigmas,
        )
        self.assertIs(gaussian_series.x_sigmas, x_sigmas)
        self.assertIs(gaussian_series.y_sigmas, y_sigmas)


class TestInterpolateDataSeries_ValueTolerance(unittest.TestCase):

    def test_keeps_the_tolerance_of_its_input(
        self,
    ) -> None:
        value_tolerance = validate_tolerances.Tolerance()
        x_values = 1e6 + numpy.array([0.0, 1e-7, 2e-7, 3e-7, 4e-7])
        data_series = series_types.DataSeries(
            x_values=x_values,
            y_values=numpy.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            value_tolerance=value_tolerance,
        )
        interpolated_series = interpolate_series.interpolate_data_series(
            data_series=data_series,
            x_interp=x_values,
        )
        self.assertEqual(interpolated_series.value_tolerance, value_tolerance)


## } U-TEST
