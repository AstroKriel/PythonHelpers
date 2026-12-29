## { MODULE

##
## === DEPENDENCIES
##

## personal
from heimdall import validate_types

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models

##
## === GAUSSIAN RANDOM FIELDS
##


def generate_gaussian_random_3d_sfield(
    *,
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
    filter_length: float,
    field_name: str,
    latex_label: str,
    sim_time: float | None = None,
) -> field_models.ScalarField_3D:
    """
    Generate a 3D Gaussian random scalar field by filtering white noise with `exp(-(f L)^2 / 2)`, where `f` is in cycles
    per cell and `L` is `filter_length` in cells.

    The filter length is not the correlation length that `compute_correlation_length` returns, which is the average
    wavelength: about `sqrt(pi) L` cells for a 2D slice of this field. See
    `generate_farrays.generate_gaussian_random_3d_sarray` for how the autocorrelation falls.
    """
    domain_models.ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
    )
    validate_types.ensure_finite_float(
        param=filter_length,
        param_name="<filter_length>",
        allow_none=False,
        require_positive=True,
    )
    sarray_3d = generate_farrays.generate_gaussian_random_3d_sarray(
        resolution=uniform_grid_domain_3d.resolution,
        filter_length=filter_length,
    )
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )


##
## === POWER-LAW RANDOM FIELDS
##


def generate_powerlaw_random_3d_sfield(
    *,
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
    spectrum_exponent: float,
    field_name: str,
    latex_label: str,
    sim_time: float | None = None,
) -> field_models.ScalarField_3D:
    """
    Generate a 3D Gaussian random scalar field whose shell-integrated power spectrum goes as
    E(k) ~ k^{spectrum_exponent}.
    """
    domain_models.ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
    )
    validate_types.ensure_finite_float(
        param=spectrum_exponent,
        param_name="<spectrum_exponent>",
        allow_none=False,
        require_positive=False,
    )
    sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
        resolution=uniform_grid_domain_3d.resolution,
        spectrum_exponent=spectrum_exponent,
    )
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )


def generate_anisotropic_powerlaw_random_3d_sfield(
    *,
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
    spectrum_exponent_perpendicular: float,
    spectrum_exponent_parallel: float,
    field_name: str,
    latex_label: str,
    sim_time: float | None = None,
) -> field_models.ScalarField_3D:
    """
    Generate a 3D Gaussian random scalar field, with z as the parallel axis, whose power spectra go as
    E(k_perpendicular) ~ k_perpendicular^{spectrum_exponent_perpendicular} and
    E(k_parallel) ~ k_parallel^{spectrum_exponent_parallel}.
    """
    domain_models.ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
    )
    validate_types.ensure_finite_float(
        param=spectrum_exponent_perpendicular,
        param_name="<spectrum_exponent_perpendicular>",
        allow_none=False,
        require_positive=False,
    )
    validate_types.ensure_finite_float(
        param=spectrum_exponent_parallel,
        param_name="<spectrum_exponent_parallel>",
        allow_none=False,
        require_positive=False,
    )
    sarray_3d = generate_farrays.generate_anisotropic_powerlaw_random_3d_sarray(
        resolution=uniform_grid_domain_3d.resolution,
        spectrum_exponent_perpendicular=spectrum_exponent_perpendicular,
        spectrum_exponent_parallel=spectrum_exponent_parallel,
    )
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )


## } MODULE
