## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
from numpy.typing import NDArray

## local
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_fields import _field_models
from jormi.ww_fields.point_cloud.fields_3d import field_models

##
## === DATA TYPES
##


@dataclass(frozen=True)
class ScalarWLSGradientFields_PointCloud:
    """
    The WLS gradient of a point-cloud scalar field with its estimated error, as fields.

    Fields
    ---
    - `grad_vfield`:
        `d_i f`.

    - `estimated_error_vfield`:
        The estimated error of `grad_vfield` (see `farray_operators.WLSGradientFArrays`).

    - `unexplained_fraction_sfield`:
        The share of the variation across each stencil that the quadratic fit misses; in [0, 1].
    """

    grad_vfield: field_models.VectorField_PointCloud
    estimated_error_vfield: field_models.VectorField_PointCloud
    unexplained_fraction_sfield: field_models.ScalarField_PointCloud

    def __post_init__(
        self,
    ) -> None:
        field_models.ensure_pointcloud_vfield(
            vfield_pointcloud=self.grad_vfield,
            param_name="<grad_vfield>",
        )
        field_models.ensure_pointcloud_vfield(
            vfield_pointcloud=self.estimated_error_vfield,
            param_name="<estimated_error_vfield>",
        )
        field_models.ensure_pointcloud_sfield(
            sfield_pointcloud=self.unexplained_fraction_sfield,
            param_name="<unexplained_fraction_sfield>",
        )
        _ensure_same_domain(
            grad_field=self.grad_vfield,
            other_fields_by_name={
                "<estimated_error_vfield>": self.estimated_error_vfield,
                "<unexplained_fraction_sfield>": self.unexplained_fraction_sfield,
            },
        )


@dataclass(frozen=True)
class VectorWLSGradientFields_PointCloud:
    """
    The WLS gradient of a point-cloud vector field with its estimated error, as fields.

    Fields
    ---
    - `grad_r2tfield`:
        `d_i f_j`, indexed `[j, i]` as on the uniform grid.

    - `estimated_error_r2tfield`:
        The estimated error of `grad_r2tfield`, indexed the same way.

    - `unexplained_fraction_vfield`:
        The unexplained fraction of each component `f_j` (see `farray_operators.WLSGradientFArrays`).
    """

    grad_r2tfield: field_models.RankTwoTensorField_PointCloud
    estimated_error_r2tfield: field_models.RankTwoTensorField_PointCloud
    unexplained_fraction_vfield: field_models.VectorField_PointCloud

    def __post_init__(
        self,
    ) -> None:
        field_models.ensure_pointcloud_r2tfield(
            r2tfield_pointcloud=self.grad_r2tfield,
            param_name="<grad_r2tfield>",
        )
        field_models.ensure_pointcloud_r2tfield(
            r2tfield_pointcloud=self.estimated_error_r2tfield,
            param_name="<estimated_error_r2tfield>",
        )
        field_models.ensure_pointcloud_vfield(
            vfield_pointcloud=self.unexplained_fraction_vfield,
            param_name="<unexplained_fraction_vfield>",
        )
        _ensure_same_domain(
            grad_field=self.grad_r2tfield,
            other_fields_by_name={
                "<estimated_error_r2tfield>": self.estimated_error_r2tfield,
                "<unexplained_fraction_vfield>": self.unexplained_fraction_vfield,
            },
        )


##
## === HELPER FUNCTIONS
##


def _ensure_same_domain(
    *,
    grad_field: _field_models.Field,
    other_fields_by_name: dict[str, _field_models.Field],
) -> None:
    """Raise unless every field in `other_fields_by_name` lives on the domain object of `grad_field`."""
    for other_field_name, other_field in other_fields_by_name.items():
        domain_is_shared = (other_field.domain is grad_field.domain)
        if not domain_is_shared:
            raise ValueError(
                f"`{other_field_name}.domain` must be the domain of the gradient field.",
            )


def _make_error_labels(
    *,
    field_name: str,
    latex_label: str,
) -> tuple[str, str, str, str]:
    """Field names and labels of the estimated error and unexplained fraction of a gradient named `field_name`."""
    error_field_name = f"estimated_error_{field_name}"
    error_latex_label = rf"\mathrm{{estimated\ error}}\big[{latex_label}\big]"
    fraction_field_name = f"unexplained_fraction_{field_name}"
    fraction_latex_label = rf"\mathrm{{unexplained\ fraction}}\big[{latex_label}\big]"
    return error_field_name, error_latex_label, fraction_field_name, fraction_latex_label


##
## === OPERATORS WORKING ON SCALAR FIELDS
##


def compute_sfield_gradient(
    sfield_pointcloud: field_models.ScalarField_PointCloud,
    *,
    field_name: str,
    latex_label: str,
    k_neighbors: int = 20,
    weight_power: float = 2,
    min_distances: NDArray[Any] | None = None,
) -> ScalarWLSGradientFields_PointCloud:
    """
    Compute the gradient d_i f of a point-cloud scalar field at the positions of its domain, with its estimated error.

    The neighbour search comes from the domain; the fit and `min_distances` are as in the
    array-level `compute_sarray_grad`. `field_name` and `latex_label` name the gradient; its
    error and unexplained fraction take names derived from them.
    """
    sarray_pointcloud = field_models.extract_pointcloud_sarray(
        sfield_pointcloud=sfield_pointcloud,
        param_name="<sfield_pointcloud>",
    )
    point_cloud_domain = sfield_pointcloud.domain
    sim_time = sfield_pointcloud.sim_time
    wls_gradient_farrays = farray_operators.compute_sarray_grad(
        sarray_pointcloud,
        neighbor_search=point_cloud_domain.neighbor_search,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    error_field_name, error_latex_label, fraction_field_name, fraction_latex_label = _make_error_labels(
        field_name=field_name,
        latex_label=latex_label,
    )
    grad_vfield = field_models.VectorField_PointCloud.from_pointcloud_varray(
        varray_pointcloud=wls_gradient_farrays.grad_farray,
        point_cloud_domain=point_cloud_domain,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )
    estimated_error_vfield = field_models.VectorField_PointCloud.from_pointcloud_varray(
        varray_pointcloud=wls_gradient_farrays.estimated_error_farray,
        point_cloud_domain=point_cloud_domain,
        field_name=error_field_name,
        latex_label=error_latex_label,
        sim_time=sim_time,
    )
    unexplained_fraction_sfield = field_models.ScalarField_PointCloud.from_pointcloud_sarray(
        sarray_pointcloud=wls_gradient_farrays.unexplained_fraction_farray,
        point_cloud_domain=point_cloud_domain,
        field_name=fraction_field_name,
        latex_label=fraction_latex_label,
        sim_time=sim_time,
    )
    wls_gradient_fields = ScalarWLSGradientFields_PointCloud(
        grad_vfield=grad_vfield,
        estimated_error_vfield=estimated_error_vfield,
        unexplained_fraction_sfield=unexplained_fraction_sfield,
    )
    return wls_gradient_fields


##
## === OPERATORS WORKING ON VECTOR FIELDS
##


def compute_vfield_gradient(
    vfield_pointcloud: field_models.VectorField_PointCloud,
    *,
    field_name: str,
    latex_label: str,
    k_neighbors: int = 20,
    weight_power: float = 2,
    min_distances: NDArray[Any] | None = None,
) -> VectorWLSGradientFields_PointCloud:
    """
    Compute the gradient d_i f_j of a point-cloud vector field at the positions of its domain, with its estimated error.

    The gradient is indexed `[j, i]`, as on the uniform grid. The neighbour search comes from
    the domain; the fit and `min_distances` are as in the array-level `compute_varray_grad`.
    `field_name` and `latex_label` name the gradient; its error and unexplained fraction take
    names derived from them.
    """
    varray_pointcloud = field_models.extract_pointcloud_varray(
        vfield_pointcloud=vfield_pointcloud,
        param_name="<vfield_pointcloud>",
    )
    point_cloud_domain = vfield_pointcloud.domain
    sim_time = vfield_pointcloud.sim_time
    wls_gradient_farrays = farray_operators.compute_varray_grad(
        varray_pointcloud,
        neighbor_search=point_cloud_domain.neighbor_search,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    error_field_name, error_latex_label, fraction_field_name, fraction_latex_label = _make_error_labels(
        field_name=field_name,
        latex_label=latex_label,
    )
    grad_r2tfield = field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
        r2tarray_pointcloud=wls_gradient_farrays.grad_farray,
        point_cloud_domain=point_cloud_domain,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )
    estimated_error_r2tfield = field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
        r2tarray_pointcloud=wls_gradient_farrays.estimated_error_farray,
        point_cloud_domain=point_cloud_domain,
        field_name=error_field_name,
        latex_label=error_latex_label,
        sim_time=sim_time,
    )
    unexplained_fraction_vfield = field_models.VectorField_PointCloud.from_pointcloud_varray(
        varray_pointcloud=wls_gradient_farrays.unexplained_fraction_farray,
        point_cloud_domain=point_cloud_domain,
        field_name=fraction_field_name,
        latex_label=fraction_latex_label,
        sim_time=sim_time,
    )
    wls_gradient_fields = VectorWLSGradientFields_PointCloud(
        grad_r2tfield=grad_r2tfield,
        estimated_error_r2tfield=estimated_error_r2tfield,
        unexplained_fraction_vfield=unexplained_fraction_vfield,
    )
    return wls_gradient_fields


## } MODULE
