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


def generate_powerlaw_random_3d_sarray(
    *,
    resolution: tuple[int, int, int],
    alpha_perp: float,
    alpha_para: float | None = None,
) -> NDArray[Any]:
    """
    Generate a 3D random scalar array with a power-law power spectrum.

    If `alpha_para` is None, the amplitude is isotropic:
        |k|^{-alpha_perp}

    If `alpha_para` is provided, the amplitude is anisotropic:
        |k_perp|^{-alpha_perp} |k_parallel|^{-alpha_para}
    """
    _ensure_positive_3d_resolution(resolution)
    validate_types.ensure_finite_scalar(
        param=alpha_perp,
        param_name="alpha_perp",
    )
    validate_types.ensure_finite_scalar(
        param=alpha_para,
        param_name="alpha_para",
        allow_none=True,
    )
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
    if alpha_para is None:
        ## isotropic case
        k_magn_grid = numpy.sqrt(
            numpy.square(kx_grid) + numpy.square(ky_grid) + numpy.square(kz_grid),
        )
        k_magn_grid[0, 0, 0] = 1
        amplitude_sarray_3d = numpy.power(
            k_magn_grid,
            -(alpha_perp + 2.0) / 2.0,
        )
    else:
        ## anisotropic case
        k_perp_magn_grid = numpy.sqrt(kx_grid**2 + ky_grid**2)
        k_para_magn_grid = numpy.abs(kz_grid)
        k_perp_magn_grid[k_perp_magn_grid == 0] = 1
        k_para_magn_grid[k_para_magn_grid == 0] = 1
        amplitude_sarray_3d = (
            numpy.power(k_perp_magn_grid, -alpha_perp / 2.0) *
            numpy.power(k_para_magn_grid, -alpha_para / 2.0)
        )
    random_complex_sarray_3d = (
        numpy.random.randn(num_cells_x, num_cells_y, num_cells_z) +
        1j * numpy.random.randn(num_cells_x, num_cells_y, num_cells_z)
    )
    fft_sarray_3d = random_complex_sarray_3d * amplitude_sarray_3d
    sarray_3d = numpy.fft.ifftn(fft_sarray_3d).real
    return sarray_3d


## } MODULE
