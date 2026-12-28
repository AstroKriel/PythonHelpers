## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## personal
from heimdall import bounds_types

## local
from jormi.ww_data import fit_series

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


## } U-TEST
