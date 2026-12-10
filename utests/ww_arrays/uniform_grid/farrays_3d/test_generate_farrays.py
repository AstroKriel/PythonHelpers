## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays

##
## === TEST SUITES
##


class TestGenerateGaussianRandom3DSarray(unittest.TestCase):

    def test_returns_requested_shape(
        self,
    ) -> None:
        sarray_3d = generate_farrays.generate_gaussian_random_3d_sarray(
            resolution=(4, 5, 6),
            correlation_length=1.0,
        )
        self.assertEqual(
            sarray_3d.shape,
            (4, 5, 6),
        )

    def test_zero_resolution_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_gaussian_random_3d_sarray(
                resolution=(4, 0, 4),
                correlation_length=1.0,
            )

    def test_two_axis_resolution_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_gaussian_random_3d_sarray(
                resolution=(4, 4),  # type: ignore[arg-type]
                correlation_length=1.0,
            )

    def test_negative_correlation_length_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_gaussian_random_3d_sarray(
                resolution=(4, 4, 4),
                correlation_length=-1.0,
            )


class TestGeneratePowerlawRandom3DSarray(unittest.TestCase):

    def test_returns_requested_shape(
        self,
    ) -> None:
        sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=(4, 5, 6),
            alpha_perp=2.0,
            alpha_para=1.0,
        )
        self.assertEqual(
            sarray_3d.shape,
            (4, 5, 6),
        )

    def test_negative_resolution_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_powerlaw_random_3d_sarray(
                resolution=(4, -4, 4),
                alpha_perp=2.0,
            )

    def test_nonfinite_alpha_perp_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_powerlaw_random_3d_sarray(
                resolution=(4, 4, 4),
                alpha_perp=numpy.nan,
            )

    def test_nonfinite_alpha_para_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_powerlaw_random_3d_sarray(
                resolution=(4, 4, 4),
                alpha_perp=2.0,
                alpha_para=numpy.inf,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
