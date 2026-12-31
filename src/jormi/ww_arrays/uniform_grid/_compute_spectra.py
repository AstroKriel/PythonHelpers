## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import functools

from dataclasses import dataclass
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_arrays, validate_types

## local
from jormi.ww_arrays.uniform_grid import _compute_mode_numbers

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class IsotropicPowerSpectrum:
    """Shell-integrated 1D power spectrum."""

    k_bin_centers_1d: NDArray[Any]
    power_spectrum_1d: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        validate_arrays.ensure_dims(
            array=self.k_bin_centers_1d,
            param_name="<k_bin_centers_1d>",
            num_dims=1,
        )
        validate_arrays.ensure_dims(
            array=self.power_spectrum_1d,
            param_name="<power_spectrum_1d>",
            num_dims=1,
        )
        if self.k_bin_centers_1d.shape[0] != self.power_spectrum_1d.shape[0]:
            raise ValueError(
                "IsotropicPowerSpectrum arrays must have matching length:"
                f" len(k_bin_centers_1d)={self.k_bin_centers_1d.shape[0]},"
                f" len(power_spectrum_1d)={self.power_spectrum_1d.shape[0]}.",
            )


##
## === INTERNAL HELPERS
##


def ensure_isotropic_resolution(
    resolution: tuple[int, ...],
    *,
    param_name: str,
) -> None:
    """Ensure every axis in `resolution` has the same number of cells."""
    if not all(num_cells == resolution[0] for num_cells in resolution):
        raise ValueError(
            f"{param_name} assumes an isotropic grid:"
            f" got resolution={resolution} (expected every axis to match).",
        )


def ensure_farray_matches_resolution(
    farray: NDArray[Any],
    *,
    resolution: tuple[int, ...],
    num_ranks: int,
    param_name: str,
) -> None:
    """Ensure `farray` has `num_ranks` leading axes followed by trailing axes of shape `resolution`."""
    num_spatial_dims = len(resolution)
    if farray.ndim != num_ranks + num_spatial_dims:
        raise ValueError(
            f"{param_name} expects `farray.ndim == num_ranks + len(resolution)`:"
            f" got farray.ndim={farray.ndim}, num_ranks={num_ranks}, resolution={resolution}.",
        )
    if farray.shape[-num_spatial_dims:] != resolution:
        raise ValueError(
            f"{param_name} expects `farray.shape` to end with"
            f" `resolution`: got shape={farray.shape}, resolution={resolution}.",
        )


@functools.lru_cache(maxsize=10)
def compute_radial_k_magnitude(
    num_cells_per_dim: tuple[int, ...],
) -> NDArray[Any]:
    """
    Return an N-dimensional scalar array of radial wave-mode indices for an isotropic
    domain with shape `num_cells_per_dim`.

    Each entry stores the index-space distance from the central mode (k=0), so values run
    from ~0 at the center up to k_max near the edges.
    """
    validate_types.ensure_tuple_of_ints(
        param=num_cells_per_dim,
        param_name="<num_cells_per_dim>",
    )
    ensure_isotropic_resolution(
        resolution=num_cells_per_dim,
        param_name="compute_radial_k_magnitude",
    )
    centered_mode_number_grids = _compute_mode_numbers.compute_centered_mode_number_grids(num_cells_per_dim)
    k_magnitude = numpy.linalg.norm(
        numpy.stack(centered_mode_number_grids),
        axis=0,
    )
    return k_magnitude


def _integrate_over_shells(
    *,
    power_spectrum: NDArray[Any],
    resolution: tuple[int, ...],
) -> IsotropicPowerSpectrum:
    """
    Integrate an N-dimensional power spectrum over radial shells in index-space. Shell k holds every mode with
    `k - 1/2 <= |k| < k + 1/2`, for k = 1 to N/2; the k = 0 mean and the corner modes beyond N/2 + 1/2 are left out.
    """
    validate_arrays.ensure_shape(
        array=power_spectrum,
        expected_shape=resolution,
        param_name="<power_spectrum>",
    )
    ensure_isotropic_resolution(
        resolution=resolution,
        param_name="_integrate_over_shells",
    )
    num_modes = resolution[0] // 2
    k_bin_edges_1d = 0.5 + numpy.arange(num_modes + 1)
    k_bin_centers_1d = numpy.arange(1, num_modes + 1, dtype=float)
    k_magnitude = compute_radial_k_magnitude(num_cells_per_dim=resolution)
    k_bin_mapping = numpy.digitize(
        x=k_magnitude,
        bins=k_bin_edges_1d,
    )
    power_spectrum_1d = numpy.bincount(
        k_bin_mapping.ravel(),
        weights=power_spectrum.ravel(),
        minlength=num_modes + 1,
    )[1:num_modes + 1]
    return IsotropicPowerSpectrum(
        k_bin_centers_1d=k_bin_centers_1d,
        power_spectrum_1d=power_spectrum_1d,
    )


##
## === PUBLIC FUNCTIONS
##


def compute_power_spectrum_farray(
    *,
    farray: NDArray[Any],
    resolution: tuple[int, ...],
    num_ranks: int,
) -> NDArray[Any]:
    """
    Compute the power spectrum of a field array whose trailing `len(resolution)` axes are
    the spatial grid, preceded by `num_ranks` leading component axes, e.g. 0 for a scalar,
    1 for a vector, 2 for a rank-2 tensor.

    Sums |f(k)|^2 over every leading component axis; the same FFT kernel serves any rank and
    any number of spatial dimensions. `num_ranks` is required (not inferred from shape) so a
    malformed array with an unexpected number of leading axes raises instead of silently
    being summed over as if it were a different, valid rank.
    """
    validate_arrays.ensure_array(
        array=farray,
        param_name="<farray>",
    )
    validate_types.ensure_tuple_of_ints(
        param=resolution,
        param_name="<resolution>",
        allow_none=False,
    )
    validate_types.ensure_finite_int(
        param=num_ranks,
        param_name="<num_ranks>",
        require_positive=True,
    )
    ensure_farray_matches_resolution(
        farray,
        resolution=resolution,
        num_ranks=num_ranks,
        param_name="compute_power_spectrum_farray",
    )
    ensure_isotropic_resolution(
        resolution=resolution,
        param_name="compute_power_spectrum_farray",
    )
    num_spatial_dims = len(resolution)
    spatial_axes = tuple(
        range(
            -num_spatial_dims,
            0,
        ),
    )
    shifted_fft_farray = numpy.fft.fftshift(
        numpy.fft.fftn(
            farray,
            axes=spatial_axes,
            norm="forward",
        ),
        axes=spatial_axes,
    )
    return numpy.sum(
        numpy.square(
            numpy.abs(
                shifted_fft_farray,
            ),
        ),
        axis=tuple(range(num_ranks)),
    )


def compute_isotropic_power_spectrum_farray(
    *,
    farray: NDArray[Any],
    resolution: tuple[int, ...],
    num_ranks: int,
) -> IsotropicPowerSpectrum:
    """Compute the 1D (shell-integrated) power spectrum of a field array of any rank."""
    power_spectrum = compute_power_spectrum_farray(
        farray=farray,
        resolution=resolution,
        num_ranks=num_ranks,
    )
    return _integrate_over_shells(
        power_spectrum=power_spectrum,
        resolution=resolution,
    )


def compute_correlation_length_farray(
    *,
    farray: NDArray[Any],
    resolution: tuple[int, ...],
    domain_lengths: tuple[float, ...],
    num_ranks: int,
) -> float:
    """
    Compute the correlation length (integral scale) of a field array of any rank: the average wavelength of its
    fluctuations, weighted by their power, `sum(P / |k|) / sum(P)`.

    The result has the units of `domain_lengths`. `|k|` is in cycles per length, so a single wave has its own wavelength
    as its correlation length, and no factor of 2 pi appears. This is usually longer than the separation over which the
    autocorrelation falls, which is also often called a correlation length. Every mode counts except the mean, and the
    axes can differ in resolution and in length. The field is treated as periodic: where it is not, the jump across the
    boundary counts as a fluctuation, which makes the result less accurate.
    """
    validate_arrays.ensure_finite_array(
        array=farray,
        param_name="<farray>",
    )
    ensure_farray_matches_resolution(
        farray,
        resolution=resolution,
        num_ranks=num_ranks,
        param_name="compute_correlation_length_farray",
    )
    num_spatial_dims = len(resolution)
    num_domain_lengths = len(domain_lengths)
    if num_domain_lengths != num_spatial_dims:
        raise ValueError(
            "`<domain_lengths>` needs one length per grid axis;"
            f" got domain_lengths={domain_lengths}, resolution={resolution}.",
        )
    for domain_length in domain_lengths:
        validate_types.ensure_finite_scalar(
            param=domain_length,
            param_name="<domain_lengths>",
            require_positive=True,
            allow_zero=False,
        )
    spatial_axes = tuple(
        range(
            -num_spatial_dims,
            0,
        ),
    )
    component_axes = tuple(range(num_ranks))
    component_ranges = numpy.ptp(farray, axis=spatial_axes)
    is_uniform = numpy.all(component_ranges == 0.0)
    if is_uniform:
        raise ValueError(
            "`<farray>` has the same value everywhere, so it has no fluctuations and its correlation length is undefined.",
        )
    fft_farray = numpy.fft.fftn(
        farray,
        axes=spatial_axes,
        norm="forward",
    )
    component_power = numpy.square(numpy.abs(fft_farray))
    power_spectrum = numpy.sum(component_power, axis=component_axes)
    mode_number_grids = _compute_mode_numbers.compute_mode_number_grids(resolution)
    wavenumber_grids = [
        _mode_number_grid / _domain_length
        for _mode_number_grid, _domain_length in zip(mode_number_grids, domain_lengths, strict=True)
    ]
    wavenumbers = numpy.stack(wavenumber_grids)
    wavenumber_magnitude = numpy.linalg.norm(wavenumbers, axis=0)
    is_fluctuation = wavenumber_magnitude > 0.0
    fluctuation_power = power_spectrum[is_fluctuation]
    wavelengths = 1.0 / wavenumber_magnitude[is_fluctuation]
    total_power = numpy.sum(fluctuation_power)
    mean_wavelength = numpy.sum(fluctuation_power * wavelengths) / total_power
    return float(mean_wavelength)


## } MODULE
