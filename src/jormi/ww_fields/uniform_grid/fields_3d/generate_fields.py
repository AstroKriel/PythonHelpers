## { MODULE

##
## === DEPENDENCIES
##

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
)
from jormi.ww_validation import validate_types

##
## === GAUSSIAN RANDOM FIELDS
##


def generate_gaussian_random_3d_sfield(
    *,
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
    correlation_length: float,
    field_name: str,
    latex_label: str,
    sim_time: float | None = None,
) -> field_models.ScalarField_3D:
    """Generate a 3D scalar field with a Gaussian correlation length."""
    domain_models.ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
    )
    validate_types.ensure_finite_float(
        param=correlation_length,
        param_name="<correlation_length>",
        allow_none=False,
        require_positive=True,
    )
    sarray_3d = generate_farrays.generate_gaussian_random_3d_sarray(
        resolution=uniform_grid_domain_3d.resolution,
        correlation_length=correlation_length,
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
    alpha_perp: float,
    alpha_para: float | None = None,
    field_name: str,
    latex_label: str,
    sim_time: float | None = None,
) -> field_models.ScalarField_3D:
    """Generate a 3D scalar field with a power-law power spectrum."""
    domain_models.ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
    )
    validate_types.ensure_finite_float(
        param=alpha_perp,
        param_name="<alpha_perp>",
        allow_none=False,
        require_positive=False,
    )
    if alpha_para is not None:
        validate_types.ensure_finite_float(
            param=alpha_para,
            param_name="<alpha_para>",
            allow_none=False,
            require_positive=False,
        )
    sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
        resolution=uniform_grid_domain_3d.resolution,
        alpha_perp=alpha_perp,
        alpha_para=alpha_para,
    )
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )


## } MODULE
