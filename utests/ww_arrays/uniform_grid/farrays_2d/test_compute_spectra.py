## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

from numpy.typing import NDArray

## local
from jormi.ww_arrays.uniform_grid.farrays_2d import compute_spectra

##
## === TEST SUITES
##


class TestSarrayPowerSpectrum(unittest.TestCase):

    def test_peak_at_pure_mode(
        self,
    ) -> None:
        num_cells = 16
        resolution_2d = (num_cells, num_cells)
        cell_indices = numpy.arange(num_cells)
        sarray_2d = numpy.broadcast_to(
            numpy.cos(2.0 * numpy.pi * 2 * cell_indices / num_cells)[:, numpy.newaxis],
            resolution_2d,
        ).copy()
        spectrum = compute_spectra.compute_isotropic_power_spectrum_sarray(
            sarray_2d=sarray_2d,
            resolution_2d=resolution_2d,
        )
        peak_index = int(numpy.argmax(spectrum.power_spectrum_1d))
        self.assertEqual(spectrum.k_bin_centers_1d[peak_index], 2)


class TestVarrayPowerSpectrum(unittest.TestCase):
    """
    Verify the vector spectrum is built by FFT-ing each component and summing
    |.|^2 in k-space, not by FFT-ing the real-space magnitude.
    """

    def test_reduces_to_scalar_spectrum_for_single_nonzero_component(
        self,
    ) -> None:
        for num_cells in (8, 16):
            resolution_2d = (num_cells, num_cells)
            random_generator = numpy.random.default_rng(0)
            comp_x = random_generator.standard_normal(resolution_2d)
            varray_2d = numpy.zeros((2, *resolution_2d))
            varray_2d[0] = comp_x
            vector_spectrum = compute_spectra.compute_isotropic_power_spectrum_varray(
                varray_2d=varray_2d,
                resolution_2d=resolution_2d,
            )
            scalar_spectrum = compute_spectra.compute_isotropic_power_spectrum_sarray(
                sarray_2d=comp_x,
                resolution_2d=resolution_2d,
            )
            numpy.testing.assert_allclose(
                vector_spectrum.power_spectrum_1d,
                scalar_spectrum.power_spectrum_1d,
                err_msg=
                f"Vector spectrum with one nonzero component should match the scalar spectrum for N={num_cells}",
            )

    def test_parseval_total_power_matches_real_space_energy(
        self,
    ) -> None:
        for num_cells in (8, 16):
            resolution_2d = (num_cells, num_cells)
            random_generator = numpy.random.default_rng(1)
            varray_2d = random_generator.standard_normal((2, *resolution_2d))
            power_spectrum_2d = compute_spectra.compute_power_spectrum_farray(
                farray_2d=varray_2d,
                resolution_2d=resolution_2d,
                num_ranks=1,
            )
            total_power_k_space = numpy.sum(power_spectrum_2d)
            total_power_real_space = numpy.sum(numpy.square(varray_2d)) / (num_cells**2)
            numpy.testing.assert_allclose(
                total_power_k_space,
                total_power_real_space,
                rtol=1e-10,
                err_msg=f"Parseval mismatch for N={num_cells}",
            )

    def test_rejects_wrong_leading_axis_length(
        self,
    ) -> None:
        num_cells = 8
        resolution_2d = (num_cells, num_cells)
        random_generator = numpy.random.default_rng(2)
        with self.assertRaises(ValueError):
            compute_spectra.compute_isotropic_power_spectrum_varray(
                varray_2d=random_generator.standard_normal((3, *resolution_2d)),
                resolution_2d=resolution_2d,
            )


class TestCorrelationLength(unittest.TestCase):

    def _make_wave(
        self,
        *,
        resolution_2d: tuple[int, int],
        mode_numbers: tuple[int, int],
    ) -> NDArray[numpy.floating]:
        """Make a cosine that repeats `mode_numbers` times along each axis."""
        num_x0_cells, num_x1_cells = resolution_2d
        x0_phase = mode_numbers[0] * numpy.arange(num_x0_cells) / num_x0_cells
        x1_phase = mode_numbers[1] * numpy.arange(num_x1_cells) / num_x1_cells
        phase = numpy.add.outer(x0_phase, x1_phase)
        return numpy.cos(2.0 * numpy.pi * phase)

    def _compute_correlation_length(
        self,
        *,
        sarray_2d: NDArray[numpy.floating],
        domain_lengths_2d: tuple[float, float],
    ) -> float:
        num_x0_cells, num_x1_cells = sarray_2d.shape
        return compute_spectra.compute_correlation_length_farray(
            farray_2d=sarray_2d,
            resolution_2d=(num_x0_cells, num_x1_cells),
            domain_lengths_2d=domain_lengths_2d,
            num_ranks=0,
        )

    def test_single_wave_gives_its_wavelength(
        self,
    ) -> None:
        ## the axes differ in both resolution and length
        wavelengths = {
            (4, 0): 0.5,
            (0, 4): 1.5,
            (4, 4): 1.0 / numpy.hypot(1.0 / 0.5, 1.0 / 1.5),
        }
        for mode_numbers, wavelength in wavelengths.items():
            with self.subTest(mode_numbers=mode_numbers):
                sarray_2d = self._make_wave(
                    resolution_2d=(32, 48),
                    mode_numbers=mode_numbers,
                )
                correlation_length = self._compute_correlation_length(
                    sarray_2d=sarray_2d,
                    domain_lengths_2d=(2.0, 6.0),
                )
                self.assertAlmostEqual(correlation_length, wavelength)

    def test_waves_are_weighted_by_power_and_the_mean_is_ignored(
        self,
    ) -> None:
        long_wave = self._make_wave(
            resolution_2d=(32, 32),
            mode_numbers=(1, 0),
        )
        short_wave = self._make_wave(
            resolution_2d=(32, 32),
            mode_numbers=(0, 4),
        )
        correlation_length = self._compute_correlation_length(
            sarray_2d=10.0 + long_wave + 2.0 * short_wave,
            domain_lengths_2d=(1.0, 1.0),
        )
        ## twice the amplitude is four times the power
        expected_correlation_length = (1.0 * 1.0 + 4.0 * 0.25) / (1.0 + 4.0)
        self.assertAlmostEqual(correlation_length, expected_correlation_length)

    def test_uniform_array_is_refused(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "same value everywhere"):
            self._compute_correlation_length(
                sarray_2d=numpy.full((8, 8), 0.3),
                domain_lengths_2d=(1.0, 1.0),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
