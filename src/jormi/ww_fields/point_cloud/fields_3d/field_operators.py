## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
from numpy.typing import NDArray

## local
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_fields.point_cloud.fields_3d import field_models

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
) -> field_models.VectorField_PointCloud:
    """
    Compute the gradient d_i f of a point-cloud scalar field at the positions of its domain.

    The positions, periodicity and bounds come from the domain; the fit and `min_distances`
    are as in the array-level `compute_sarray_grad`.
    """
    sarray_pointcloud = field_models.extract_pointcloud_sarray(
        sfield_pointcloud=sfield_pointcloud,
        param_name="<sfield_pointcloud>",
    )
    point_cloud_domain = sfield_pointcloud.domain
    sim_time = sfield_pointcloud.sim_time
    grad_f_varray_pointcloud = farray_operators.compute_sarray_grad(
        sarray_pointcloud,
        positions=point_cloud_domain.positions,
        periodicity=point_cloud_domain.periodicity,
        domain_bounds=point_cloud_domain.domain_bounds,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    return field_models.VectorField_PointCloud.from_pointcloud_varray(
        varray_pointcloud=grad_f_varray_pointcloud,
        point_cloud_domain=point_cloud_domain,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )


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
) -> field_models.RankTwoTensorField_PointCloud:
    """
    Compute the gradient d_i f_j of a point-cloud vector field at the positions of its domain.

    The result is indexed `[j, i]`, as on the uniform grid. The positions, periodicity and
    bounds come from the domain; the fit and `min_distances` are as in the array-level
    `compute_varray_grad`.
    """
    varray_pointcloud = field_models.extract_pointcloud_varray(
        vfield_pointcloud=vfield_pointcloud,
        param_name="<vfield_pointcloud>",
    )
    point_cloud_domain = vfield_pointcloud.domain
    sim_time = vfield_pointcloud.sim_time
    grad_f_r2tarray_pointcloud = farray_operators.compute_varray_grad(
        varray_pointcloud,
        positions=point_cloud_domain.positions,
        periodicity=point_cloud_domain.periodicity,
        domain_bounds=point_cloud_domain.domain_bounds,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    return field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
        r2tarray_pointcloud=grad_f_r2tarray_pointcloud,
        point_cloud_domain=point_cloud_domain,
        field_name=field_name,
        latex_label=latex_label,
        sim_time=sim_time,
    )


## } MODULE
