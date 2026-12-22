## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_validation import validate_types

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
    correlation_length: float,
) -> NDArray[Any]:
    """Generate a 3D random scalar array with a Gaussian correlation length."""
    _ensure_positive_3d_resolution(resolution)
    validate_types.ensure_finite_scalar(
        param=correlation_length,
        param_name="correlation_length",
        require_positive=True,
    )
    num_cells_x, num_cells_y, num_cells_z = resolution
    white_noise_sarray_3d = numpy.random.normal(
        loc=0.0,
        scale=1.0,
        size=(num_cells_x, num_cells_y, num_cells_z),
    )
    ## cycles per grid length (dimensionless)
    ki_x = numpy.fft.fftfreq(num_cells_x)
    ki_y = numpy.fft.fftfreq(num_cells_y)
    ki_z = numpy.fft.fftfreq(num_cells_z)
    kx_grid, ky_grid, kz_grid = numpy.meshgrid(
        ki_x,
        ki_y,
        ki_z,
        indexing="ij",
    )
    k_magn_grid = numpy.sqrt(
        kx_grid * kx_grid + ky_grid * ky_grid + kz_grid * kz_grid,
    )
    ## Gaussian filter in k-space with lengthscale `correlation_length`
    fft_filter_sarray_3d = numpy.exp(
        -0.5 * numpy.square(k_magn_grid * correlation_length),
    )
    fft_sarray_3d = fft_filter_sarray_3d * numpy.fft.fftn(white_noise_sarray_3d)
    sarray_3d = numpy.fft.ifftn(fft_sarray_3d).real
    return sarray_3d


##
## === POWER-LAW RANDOM SARRAYS
##


def _compute_integer_k_grids(
    resolution: tuple[int, int, int],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    num_cells_x, num_cells_y, num_cells_z = resolution
    k_modes_x = numpy.fft.fftfreq(num_cells_x) * num_cells_x
    k_modes_y = numpy.fft.fftfreq(num_cells_y) * num_cells_y
    k_modes_z = numpy.fft.fftfreq(num_cells_z) * num_cells_z
    kx_grid, ky_grid, kz_grid = numpy.meshgrid(
        k_modes_x,
        k_modes_y,
        k_modes_z,
        indexing="ij",
    )
    return kx_grid, ky_grid, kz_grid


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
    kx_grid, ky_grid, kz_grid = _compute_integer_k_grids(resolution)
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
    kx_grid, ky_grid, kz_grid = _compute_integer_k_grids(resolution)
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
