## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
from numpy.typing import NDArray

## personal
from heimdall import validate_types

## local
from jormi.ww_arrays.uniform_grid.farrays_2d import compute_spectra
from jormi.ww_arrays.uniform_grid.farrays_2d.compute_spectra import (
    IsotropicPowerSpectrum as IsotropicPowerSpectrum,
)
from jormi.ww_fields.uniform_grid.fields_2d import field_models

##
## === TYPE ALIASES
##

## every concrete 2D field type this function accepts; extend this tuple (and nothing
## else) when a new rank is added to field_models.AnyField_2D
_SUPPORTED_2D_FIELD_TYPES = (
    field_models.ScalarField_2D,
    field_models.VectorField_2D,
)

##
## === INTERNAL HELPERS
##


def _extract_2d_farray(
    field_2d: field_models.AnyField_2D,
) -> NDArray[Any]:
    """Return the array of a 2D field of any supported rank."""
    validate_types.ensure_type(
        param=field_2d,
        param_name="<field_2d>",
        valid_types=_SUPPORTED_2D_FIELD_TYPES,
    )
    if isinstance(field_2d, field_models.ScalarField_2D):
        return field_models.extract_2d_sarray(sfield_2d=field_2d)
    else:
        return field_models.extract_2d_varray(vfield_2d=field_2d)


##
## === PUBLIC FUNCTIONS
##


def compute_isotropic_power_spectrum_field(
    field_2d: field_models.AnyField_2D,
) -> IsotropicPowerSpectrum:
    """Compute the 1D (shell-integrated) power spectrum of a 2D field of any rank: scalar, vector, ..."""
    return compute_spectra.compute_isotropic_power_spectrum_farray(
        farray_2d=_extract_2d_farray(field_2d),
        resolution_2d=field_2d.domain.resolution,
        num_ranks=field_2d.fdata.num_ranks,
    )


def compute_correlation_length(
    field_2d: field_models.AnyField_2D,
) -> float:
    """
    Compute the correlation length (integral scale) of a 2D field of any rank, in the units of its domain: the average
    wavelength of its fluctuations, weighted by their power. This is usually longer than the separation over
    which the autocorrelation falls, which is also often called a correlation length.

    The field is treated as periodic: where it is not, the jump across the boundary counts as a fluctuation, which makes
    the result less accurate.
    """
    return compute_spectra.compute_correlation_length_farray(
        farray_2d=_extract_2d_farray(field_2d),
        resolution_2d=field_2d.domain.resolution,
        domain_lengths_2d=field_2d.domain.domain_lengths,
        num_ranks=field_2d.fdata.num_ranks,
    )


## } MODULE
