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
from jormi.ww_fields.point_cloud.fields_3d import field_models

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SFieldGradient:
    """
    The WLS gradient of a point-cloud scalar field with its estimated error, as fields.

    Fields
    ---
    - `gradient`:
        `d_i f`.

    - `estimated_error`:
        `epsilon*_i`, the estimated error of `gradient` (see `farray_operators.WLSGradient`).

    - `unexplained_fraction`:
        `chi`, the share of the variation across each stencil that the quadratic fit misses; in [0, 1].
    """

    gradient: field_models.VectorField_PointCloud
    estimated_error: field_models.VectorField_PointCloud
    unexplained_fraction: field_models.ScalarField_PointCloud


@dataclass(frozen=True)
class VFieldGradient:
    """
    The WLS gradient of a point-cloud vector field with its estimated error, as fields.

    Fields
    ---
    - `gradient`:
        `d_i f_j`, indexed `[j, i]` as on the uniform grid.

    - `estimated_error`:
        `epsilon*_ji`, the estimated error of `gradient`, indexed the same way.

    - `unexplained_fraction`:
        `chi_j`, one per component `f_j` (see `farray_operators.WLSGradient`).
    """

    gradient: field_models.RankTwoTensorField_PointCloud
    estimated_error: field_models.RankTwoTensorField_PointCloud
    unexplained_fraction: field_models.VectorField_PointCloud


##
## === HELPER FUNCTIONS
##


def _make_error_labels(
    *,
    field_name: str,
    latex_label: str,
) -> tuple[str, str, str, str]:
    """Field names and labels of the estimated error and unexplained fraction of a gradient named `field_name`."""
    error_field_name = f"estimated_error_{field_name}"
    error_latex_label = rf"\varepsilon^*\big[{latex_label}\big]"
    fraction_field_name = f"unexplained_fraction_{field_name}"
    fraction_latex_label = rf"\chi\big[{latex_label}\big]"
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
) -> SFieldGradient:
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
    wls_gradient = farray_operators.compute_sarray_grad(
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
    sfield_gradient = SFieldGradient(
        gradient=field_models.VectorField_PointCloud.from_pointcloud_varray(
            varray_pointcloud=wls_gradient.gradient,
            point_cloud_domain=point_cloud_domain,
            field_name=field_name,
            latex_label=latex_label,
            sim_time=sim_time,
        ),
        estimated_error=field_models.VectorField_PointCloud.from_pointcloud_varray(
            varray_pointcloud=wls_gradient.estimated_error,
            point_cloud_domain=point_cloud_domain,
            field_name=error_field_name,
            latex_label=error_latex_label,
            sim_time=sim_time,
        ),
        unexplained_fraction=field_models.ScalarField_PointCloud.from_pointcloud_sarray(
            sarray_pointcloud=wls_gradient.unexplained_fraction,
            point_cloud_domain=point_cloud_domain,
            field_name=fraction_field_name,
            latex_label=fraction_latex_label,
            sim_time=sim_time,
        ),
    )
    return sfield_gradient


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
) -> VFieldGradient:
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
    wls_gradient = farray_operators.compute_varray_grad(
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
    vfield_gradient = VFieldGradient(
        gradient=field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
            r2tarray_pointcloud=wls_gradient.gradient,
            point_cloud_domain=point_cloud_domain,
            field_name=field_name,
            latex_label=latex_label,
            sim_time=sim_time,
        ),
        estimated_error=field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
            r2tarray_pointcloud=wls_gradient.estimated_error,
            point_cloud_domain=point_cloud_domain,
            field_name=error_field_name,
            latex_label=error_latex_label,
            sim_time=sim_time,
        ),
        unexplained_fraction=field_models.VectorField_PointCloud.from_pointcloud_varray(
            varray_pointcloud=wls_gradient.unexplained_fraction,
            point_cloud_domain=point_cloud_domain,
            field_name=fraction_field_name,
            latex_label=fraction_latex_label,
            sim_time=sim_time,
        ),
    )
    return vfield_gradient


## } MODULE
