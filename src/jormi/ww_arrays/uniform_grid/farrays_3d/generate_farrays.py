## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_types

## local
from jormi.ww_arrays.uniform_grid import _compute_mode_numbers

##
## === HELPER FUNCTIONS
##


def _ensure_positive_3d_resolution(
    resolution: tuple[int, int, int],
) -> None:
    validate_types.ensure_tuple_of_ints(
        param=resolution,
        param_name="resolution",
        seq_length=3,
    )
    for axis_index, num_cells in enumerate(resolution):
        validate_types.ensure_finite_int(
            param=num_cells,
            param_name=f"resolution[{axis_index}]",
            require_positive=True,
            allow_zero=False,
        )


##
## === GAUSSIAN RANDOM SARRAYS
##


def generate_gaussian_random_3d_sarray(
    *,
    resolution: tuple[int, int, int],
    filter_length: float,
) -> NDArray[Any]:
    """
    Generate a 3D Gaussian random scalar array by filtering white noise with `exp(-(f L)^2 / 2)`, where `f` is in cycles
    per cell and `L` is `filter_length` in cells.

    The autocorrelation goes as `exp(-(pi r / L)^2)`, so it falls to `1/e` at a separation of `r = L / pi` cells. That
    is not what `compute_correlation_length` measures: it returns the average wavelength, which for a 2D slice of this
    array is about `sqrt(pi) L` cells, over 5 times longer.
    """
    _ensure_positive_3d_resolution(resolution)
    validate_types.ensure_finite_scalar(
        param=filter_length,
        param_name="filter_length",
        require_positive=True,
    )
    num_cells_x, num_cells_y, num_cells_z = resolution
    white_noise_sarray_3d = numpy.random.normal(
        loc=0.0,
        scale=1.0,
        size=(num_cells_x, num_cells_y, num_cells_z),
    )
    mode_number_x_grid, mode_number_y_grid, mode_number_z_grid = _compute_mode_numbers.compute_mode_number_grids(
        resolution,
    )
    ## cycles per cell, so `filter_length` is measured in cells
    kx_grid = mode_number_x_grid / num_cells_x
    ky_grid = mode_number_y_grid / num_cells_y
    kz_grid = mode_number_z_grid / num_cells_z
    k_magn_grid = numpy.sqrt(
        kx_grid * kx_grid + ky_grid * ky_grid + kz_grid * kz_grid,
    )
    fft_filter_sarray_3d = numpy.exp(
        -0.5 * numpy.square(k_magn_grid * filter_length),
    )
    fft_sarray_3d = fft_filter_sarray_3d * numpy.fft.fftn(white_noise_sarray_3d)
    sarray_3d = numpy.fft.ifftn(fft_sarray_3d).real
    return sarray_3d


##
## === POWER-LAW RANDOM SARRAYS
##


def _compute_random_sarray_from_amplitudes(
    amplitude_sarray_3d: NDArray[Any],
) -> NDArray[Any]:
    random_complex_sarray_3d = (
        numpy.random.randn(*amplitude_sarray_3d.shape) + 1j * numpy.random.randn(*amplitude_sarray_3d.shape)
    )
    fft_sarray_3d = random_complex_sarray_3d * amplitude_sarray_3d
    sarray_3d = numpy.fft.ifftn(fft_sarray_3d).real
    return sarray_3d


def generate_powerlaw_random_3d_sarray(
    *,
    resolution: tuple[int, int, int],
    spectrum_exponent: float,
) -> NDArray[Any]:
    """
    Generate a 3D Gaussian random scalar array whose shell-integrated power spectrum goes as
    E(k) ~ k^{spectrum_exponent}, e.g. -5/3 for a Kolmogorov spectrum.
    """
    _ensure_positive_3d_resolution(resolution)
    validate_types.ensure_finite_scalar(
        param=spectrum_exponent,
        param_name="spectrum_exponent",
    )
    kx_grid, ky_grid, kz_grid = _compute_mode_numbers.compute_mode_number_grids(resolution)
    k_magnitude_grid = numpy.sqrt(
        numpy.square(kx_grid) + numpy.square(ky_grid) + numpy.square(kz_grid),
    )
    k_magnitude_grid[0, 0, 0] = 1
    ## a shell of radius k holds ~k^2 modes, so each mode carries power k^{spectrum_exponent - 2}
    amplitude_sarray_3d = numpy.power(
        k_magnitude_grid,
        (spectrum_exponent - 2.0) / 2.0,
    )
    sarray_3d = _compute_random_sarray_from_amplitudes(amplitude_sarray_3d)
    return sarray_3d


def generate_anisotropic_powerlaw_random_3d_sarray(
    *,
    resolution: tuple[int, int, int],
    spectrum_exponent_perpendicular: float,
    spectrum_exponent_parallel: float,
) -> NDArray[Any]:
    """
    Generate a 3D Gaussian random scalar array, with z as the parallel axis, whose power spectra go as
    E(k_perpendicular) ~ k_perpendicular^{spectrum_exponent_perpendicular} and
    E(k_parallel) ~ k_parallel^{spectrum_exponent_parallel}.
    """
    _ensure_positive_3d_resolution(resolution)
    validate_types.ensure_finite_scalar(
        param=spectrum_exponent_perpendicular,
        param_name="spectrum_exponent_perpendicular",
    )
    validate_types.ensure_finite_scalar(
        param=spectrum_exponent_parallel,
        param_name="spectrum_exponent_parallel",
    )
    kx_grid, ky_grid, kz_grid = _compute_mode_numbers.compute_mode_number_grids(resolution)
    k_perpendicular_magnitude_grid = numpy.sqrt(
        numpy.square(kx_grid) + numpy.square(ky_grid),
    )
    k_parallel_magnitude_grid = numpy.abs(kz_grid)
    k_perpendicular_magnitude_grid[k_perpendicular_magnitude_grid == 0] = 1
    k_parallel_magnitude_grid[k_parallel_magnitude_grid == 0] = 1
    ## a perpendicular ring of radius k_perpendicular holds ~k_perpendicular modes, so each mode
    ## carries power k_perpendicular^{spectrum_exponent_perpendicular - 1}
    amplitude_sarray_3d = (
        numpy.power(
            k_perpendicular_magnitude_grid,
            (spectrum_exponent_perpendicular - 1.0) / 2.0,
        ) * numpy.power(
            k_parallel_magnitude_grid,
            spectrum_exponent_parallel / 2.0,
        )
    )
    sarray_3d = _compute_random_sarray_from_amplitudes(amplitude_sarray_3d)
    return sarray_3d


## } MODULE
