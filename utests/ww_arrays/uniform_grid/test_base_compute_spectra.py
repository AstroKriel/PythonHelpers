## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays.uniform_grid import _compute_spectra
from jormi.ww_arrays.uniform_grid._compute_spectra import IsotropicPowerSpectrum

_N = 8

## resolutions covering every supported spatial dimensionality
_RESOLUTIONS = ((8, 8, 8), (8, 8), (8, ))

##
## === TEST SUITES
##


class TestIsotropicPowerSpectrum(unittest.TestCase):

    def test_accepts_matching_lengths(
        self,
    ) -> None:
        IsotropicPowerSpectrum(
            k_bin_centers_1d=numpy.arange(_N, dtype=float),
            power_spectrum_1d=numpy.zeros(_N),
        )

    def test_rejects_mismatched_lengths(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            IsotropicPowerSpectrum(
                k_bin_centers_1d=numpy.arange(_N, dtype=float),
                power_spectrum_1d=numpy.zeros(_N + 1),
            )

    def test_rejects_2d_k_bin_centers(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            IsotropicPowerSpectrum(
                k_bin_centers_1d=numpy.zeros((_N, _N)),
                power_spectrum_1d=numpy.zeros(_N),
            )

    def test_rejects_2d_spectrum(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            IsotropicPowerSpectrum(
                k_bin_centers_1d=numpy.arange(_N, dtype=float),
                power_spectrum_1d=numpy.zeros((_N, _N)),
            )

    def test_lengths_match_after_construction(
        self,
    ) -> None:
        spectrum = IsotropicPowerSpectrum(
            k_bin_centers_1d=numpy.arange(_N, dtype=float),
            power_spectrum_1d=numpy.zeros(_N),
        )
        self.assertEqual(
            spectrum.k_bin_centers_1d.shape[0],
            spectrum.power_spectrum_1d.shape[0],
        )


class TestGenericPowerSpectrumKernel(unittest.TestCase):
    """
    compute_power_spectrum_farray must serve any rank and any number of spatial
    dimensions through the same code path: zero leading axes for a scalar, one for a
    vector, two for a rank-2 tensor, etc. No per-rank or per-dimension reimplementation.
    """

    def test_scalar_vector_tensor_share_one_kernel(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(3)
        for resolution in _RESOLUTIONS:
            num_cells = resolution[0]
            num_spatial_dims = len(resolution)
            for leading_shape in [(), (3, ), (3, 3), (2, 4)]:
                farray = random_generator.standard_normal((*leading_shape, *resolution))
                power_spectrum = _compute_spectra.compute_power_spectrum_farray(
                    farray=farray,
                    resolution=resolution,
                    num_ranks=len(leading_shape),
                )
                self.assertEqual(
                    power_spectrum.shape,
                    resolution,
                    msg=(
                        f"Leading component axes {leading_shape} did not collapse to a"
                        f" pure spatial spectrum for resolution={resolution}"
                    ),
                )
                ## Parseval must hold regardless of how many leading component axes are summed over
                total_power_k_space = numpy.sum(power_spectrum)
                total_power_real_space = numpy.sum(numpy.square(farray)) / (num_cells**num_spatial_dims)
                numpy.testing.assert_allclose(
                    total_power_k_space,
                    total_power_real_space,
                    rtol=1e-10,
                    err_msg=f"Parseval mismatch for leading_shape={leading_shape}, resolution={resolution}",
                )

    def test_leading_rank_reduces_to_scalar_for_single_nonzero_component(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(4)
        for resolution in _RESOLUTIONS:
            comp_sarray = random_generator.standard_normal(resolution)
            farray = numpy.zeros((3, 3, *resolution))
            farray[0, 0] = comp_sarray
            centered_spectrum = _compute_spectra.compute_power_spectrum_farray(
                farray=farray,
                resolution=resolution,
                num_ranks=2,
            )
            scalar_spectrum = _compute_spectra.compute_isotropic_power_spectrum_farray(
                farray=comp_sarray,
                resolution=resolution,
                num_ranks=0,
            )
            rank2_spectrum = _compute_spectra._integrate_over_shells(
                power_spectrum=centered_spectrum,
                resolution=resolution,
            )
            numpy.testing.assert_allclose(
                rank2_spectrum.power_spectrum_1d,
                scalar_spectrum.power_spectrum_1d,
                err_msg=(
                    "Rank-2 leading shape with one nonzero component should match the"
                    f" scalar spectrum for resolution={resolution}"
                ),
            )

    def test_rejects_non_ndarray_farray(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            _compute_spectra.compute_power_spectrum_farray(
                farray=[[1.0, 2.0], [3.0, 4.0]],  # pyright: ignore[reportArgumentType]
                resolution=(8, 8, 8),
                num_ranks=0,
            )

    def test_rejects_non_isotropic_resolution(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(5)
        with self.assertRaises(ValueError):
            _compute_spectra.compute_power_spectrum_farray(
                farray=random_generator.standard_normal((8, 16)),
                resolution=(8, 16),
                num_ranks=0,
            )

    def test_rejects_num_ranks_mismatch(
        self,
    ) -> None:
        ## an array with the wrong number of leading axes must raise, not be silently
        ## reinterpreted as a different, valid rank
        random_generator = numpy.random.default_rng(6)
        for resolution in _RESOLUTIONS:
            farray = random_generator.standard_normal((3, 4, *resolution))
            with self.assertRaises(ValueError):
                _compute_spectra.compute_power_spectrum_farray(
                    farray=farray,
                    resolution=resolution,
                    num_ranks=1,
                )


class TestIntegrateOverShells(unittest.TestCase):
    """A mode at index-space distance |k| from the centre lands in the shell of the nearest integer k."""

    def _integrate_single_mode(
        self,
        *,
        k_offset: tuple[int, int, int],
    ) -> IsotropicPowerSpectrum:
        resolution = (_N, _N, _N)
        power_spectrum = numpy.zeros(resolution)
        mode_index = tuple(_N // 2 + _offset for _offset in k_offset)
        power_spectrum[mode_index] = 1.0
        return _compute_spectra._integrate_over_shells(
            power_spectrum=power_spectrum,
            resolution=resolution,
        )

    def _assert_mode_lands_in_shell(
        self,
        *,
        k_offset: tuple[int, int, int],
        expected_shell: int,
    ) -> None:
        spectrum = self._integrate_single_mode(k_offset=k_offset)
        shell_is_expected = spectrum.k_bin_centers_1d == expected_shell
        numpy.testing.assert_array_equal(
            spectrum.power_spectrum_1d,
            numpy.where(shell_is_expected, 1.0, 0.0),
            err_msg=f"the mode at k_offset={k_offset} should land only in shell k={expected_shell}",
        )

    def test_bin_centers_are_the_integer_shells(
        self,
    ) -> None:
        spectrum = self._integrate_single_mode(k_offset=(1, 0, 0))
        numpy.testing.assert_array_equal(
            spectrum.k_bin_centers_1d,
            numpy.arange(1, _N // 2 + 1),
        )

    def test_axis_mode_lands_in_its_shell(
        self,
    ) -> None:
        self._assert_mode_lands_in_shell(
            k_offset=(2, 0, 0),
            expected_shell=2,
        )

    def test_diagonal_mode_rounds_down_to_the_nearest_shell(
        self,
    ) -> None:
        ## |k| = sqrt(2) ~ 1.41
        self._assert_mode_lands_in_shell(
            k_offset=(1, 1, 0),
            expected_shell=1,
        )

    def test_off_axis_mode_rounds_down_to_the_nearest_shell(
        self,
    ) -> None:
        ## |k| = sqrt(6) ~ 2.45
        self._assert_mode_lands_in_shell(
            k_offset=(2, 1, 1),
            expected_shell=2,
        )

    def test_nyquist_mode_lands_in_the_last_shell(
        self,
    ) -> None:
        self._assert_mode_lands_in_shell(
            k_offset=(-_N // 2, 0, 0),
            expected_shell=_N // 2,
        )

    def test_shells_hold_every_mode_from_half_to_nyquist_plus_half(
        self,
    ) -> None:
        resolution = (_N, _N, _N)
        random_generator = numpy.random.default_rng(7)
        power_spectrum = random_generator.random(resolution)
        spectrum = _compute_spectra._integrate_over_shells(
            power_spectrum=power_spectrum,
            resolution=resolution,
        )
        k_magnitude = _compute_spectra.compute_radial_k_magnitude(num_cells_per_dim=resolution)
        mode_is_in_a_shell = (k_magnitude >= 0.5) & (k_magnitude < _N // 2 + 0.5)
        numpy.testing.assert_allclose(
            numpy.sum(spectrum.power_spectrum_1d),
            numpy.sum(power_spectrum[mode_is_in_a_shell]),
            rtol=1e-12,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
