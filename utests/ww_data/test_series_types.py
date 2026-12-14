## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_data import series_types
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


## } U-TEST
