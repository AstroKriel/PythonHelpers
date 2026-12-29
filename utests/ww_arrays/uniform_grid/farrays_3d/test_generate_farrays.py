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

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays

## the lowest shells hold too few modes for a clean power law, so fits start at k = 4
_NUM_CELLS_PER_AXIS = 64
_FIT_K_MIN = 4
_FIT_K_MAX = 24
_EXPONENT_TOLERANCE = 0.1

##
## === HELPERS
##


def _compute_binned_spectrum_exponent(
    *,
    sarray_3d: NDArray[Any],
    k_bin_index_grid: NDArray[Any],
) -> float:
    power_grid = numpy.square(numpy.abs(numpy.fft.fftn(sarray_3d)))
    binned_power = numpy.bincount(
        k_bin_index_grid.ravel(),
        weights=power_grid.ravel(),
    )
    k_bin_indices = numpy.arange(binned_power.size)
    is_bin_fitted = (k_bin_indices >= _FIT_K_MIN) & (k_bin_indices <= _FIT_K_MAX)
    fitted_slope, _ = numpy.polyfit(
        numpy.log10(k_bin_indices[is_bin_fitted]),
        numpy.log10(binned_power[is_bin_fitted]),
        deg=1,
    )
    spectrum_exponent = float(fitted_slope)
    return spectrum_exponent


def _compute_integer_k_grids() -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    k_modes = numpy.fft.fftfreq(_NUM_CELLS_PER_AXIS) * _NUM_CELLS_PER_AXIS
    kx_grid, ky_grid, kz_grid = numpy.meshgrid(
        k_modes,
        k_modes,
        k_modes,
        indexing="ij",
    )
    return kx_grid, ky_grid, kz_grid


##
## === TEST SUITES
##


class TestGenerateGaussianRandom3DSarray(unittest.TestCase):

    def test_returns_requested_shape(
        self,
    ) -> None:
        sarray_3d = generate_farrays.generate_gaussian_random_3d_sarray(
            resolution=(4, 5, 6),
            filter_length=1.0,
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
                filter_length=1.0,
            )

    def test_two_axis_resolution_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_gaussian_random_3d_sarray(
                resolution=(4, 4),  # pyright: ignore[reportArgumentType]
                filter_length=1.0,
            )

    def test_negative_filter_length_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_gaussian_random_3d_sarray(
                resolution=(4, 4, 4),
                filter_length=-1.0,
            )

    def test_autocorrelation_follows_correlation_length(
        self,
    ) -> None:
        filter_length = 10.0
        correlation_length = filter_length / (2.0 * numpy.pi)
        lag = 3
        numpy.random.seed(0)
        sarray_3d = generate_farrays.generate_gaussian_random_3d_sarray(
            resolution=(_NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS),
            filter_length=filter_length,
        )
        fluctuation_sarray_3d = sarray_3d - numpy.mean(sarray_3d)
        autocorrelation_sarray_3d = numpy.fft.ifftn(
            numpy.square(numpy.abs(numpy.fft.fftn(fluctuation_sarray_3d))),
        ).real
        measured_autocorrelation = numpy.mean(
            [
                autocorrelation_sarray_3d[lag, 0, 0],
                autocorrelation_sarray_3d[0, lag, 0],
                autocorrelation_sarray_3d[0, 0, lag],
            ]
        ) / autocorrelation_sarray_3d[0, 0, 0]
        expected_autocorrelation = numpy.exp(-lag**2 / (4.0 * correlation_length**2))
        self.assertAlmostEqual(
            float(measured_autocorrelation),
            float(expected_autocorrelation),
            delta=0.05,
        )


class TestGeneratePowerlawRandom3DSarray(unittest.TestCase):

    def test_returns_requested_shape(
        self,
    ) -> None:
        sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=(4, 5, 6),
            spectrum_exponent=-2.0,
        )
        self.assertEqual(
            sarray_3d.shape,
            (4, 5, 6),
        )

    def test_shell_spectrum_follows_exponent(
        self,
    ) -> None:
        numpy.random.seed(0)
        sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=(_NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS),
            spectrum_exponent=-5 / 3,
        )
        kx_grid, ky_grid, kz_grid = _compute_integer_k_grids()
        k_shell_index_grid = numpy.rint(
            numpy.sqrt(numpy.square(kx_grid) + numpy.square(ky_grid) + numpy.square(kz_grid)),
        ).astype(int)
        measured_exponent = _compute_binned_spectrum_exponent(
            sarray_3d=sarray_3d,
            k_bin_index_grid=k_shell_index_grid,
        )
        self.assertAlmostEqual(
            measured_exponent,
            -5 / 3,
            delta=_EXPONENT_TOLERANCE,
        )

    def test_negative_resolution_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_powerlaw_random_3d_sarray(
                resolution=(4, -4, 4),
                spectrum_exponent=-2.0,
            )

    def test_nonfinite_spectrum_exponent_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_powerlaw_random_3d_sarray(
                resolution=(4, 4, 4),
                spectrum_exponent=numpy.nan,
            )


class TestGenerateAnisotropicPowerlawRandom3DSarray(unittest.TestCase):

    def test_returns_requested_shape(
        self,
    ) -> None:
        sarray_3d = generate_farrays.generate_anisotropic_powerlaw_random_3d_sarray(
            resolution=(4, 5, 6),
            spectrum_exponent_perpendicular=-2.0,
            spectrum_exponent_parallel=-1.0,
        )
        self.assertEqual(
            sarray_3d.shape,
            (4, 5, 6),
        )

    def test_perpendicular_spectrum_follows_exponent(
        self,
    ) -> None:
        numpy.random.seed(0)
        sarray_3d = generate_farrays.generate_anisotropic_powerlaw_random_3d_sarray(
            resolution=(_NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS),
            spectrum_exponent_perpendicular=-5 / 3,
            spectrum_exponent_parallel=-2.0,
        )
        kx_grid, ky_grid, _ = _compute_integer_k_grids()
        k_perpendicular_ring_index_grid = numpy.rint(
            numpy.sqrt(numpy.square(kx_grid) + numpy.square(ky_grid)),
        ).astype(int)
        measured_exponent = _compute_binned_spectrum_exponent(
            sarray_3d=sarray_3d,
            k_bin_index_grid=k_perpendicular_ring_index_grid,
        )
        self.assertAlmostEqual(
            measured_exponent,
            -5 / 3,
            delta=_EXPONENT_TOLERANCE,
        )

    def test_parallel_spectrum_follows_exponent(
        self,
    ) -> None:
        ## a perpendicular exponent of 1 gives every mode in a k_parallel plane equal power,
        ## so the few lowest-k_perpendicular modes do not dominate each plane
        numpy.random.seed(0)
        sarray_3d = generate_farrays.generate_anisotropic_powerlaw_random_3d_sarray(
            resolution=(_NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS, _NUM_CELLS_PER_AXIS),
            spectrum_exponent_perpendicular=1.0,
            spectrum_exponent_parallel=-2.0,
        )
        _, _, kz_grid = _compute_integer_k_grids()
        k_parallel_index_grid = numpy.abs(kz_grid).astype(int)
        measured_exponent = _compute_binned_spectrum_exponent(
            sarray_3d=sarray_3d,
            k_bin_index_grid=k_parallel_index_grid,
        )
        self.assertAlmostEqual(
            measured_exponent,
            -2.0,
            delta=_EXPONENT_TOLERANCE,
        )

    def test_negative_resolution_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_anisotropic_powerlaw_random_3d_sarray(
                resolution=(4, -4, 4),
                spectrum_exponent_perpendicular=-2.0,
                spectrum_exponent_parallel=-1.0,
            )

    def test_nonfinite_spectrum_exponent_perpendicular_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_anisotropic_powerlaw_random_3d_sarray(
                resolution=(4, 4, 4),
                spectrum_exponent_perpendicular=numpy.nan,
                spectrum_exponent_parallel=-1.0,
            )

    def test_nonfinite_spectrum_exponent_parallel_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            generate_farrays.generate_anisotropic_powerlaw_random_3d_sarray(
                resolution=(4, 4, 4),
                spectrum_exponent_perpendicular=-2.0,
                spectrum_exponent_parallel=numpy.inf,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
