## { MODULE

##
## === DEPENDENCIES
##

## local
from jormi.ww_arrays.point_cloud.farrays_3d import resample_onto_uniform_grid
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.point_cloud.fields_3d import domain_models as point_cloud_domain_models
from jormi.ww_fields.point_cloud.fields_3d import field_models as point_cloud_field_models
from jormi.ww_fields.uniform_grid.fields_3d import domain_models as uniform_grid_domain_models
from jormi.ww_fields.uniform_grid.fields_3d import field_models as uniform_grid_field_models

##
## === HELPER FUNCTIONS
##


def _ensure_grid_inside_point_cloud_domain(
    *,
    uniform_grid_domain_3d: uniform_grid_domain_models.UniformGridDomain_3D,
    point_cloud_domain_3d: point_cloud_domain_models.PointCloudDomain_3D,
) -> None:
    """Raise unless the grid lies in the point-cloud domain, and is periodic only along axes where it spans a periodic one."""
    for axis_index in range(3):
        axis_label = cartesian_axes.get_axis_label(axis_index)
        grid_bounds = uniform_grid_domain_3d.domain_bounds[axis_index]
        cloud_bounds = point_cloud_domain_3d.domain_bounds[axis_index]
        grid_is_inside = (cloud_bounds.lower
                          <= grid_bounds.lower) and (grid_bounds.upper <= cloud_bounds.upper)
        if not grid_is_inside:
            raise ValueError(
                f"`<uniform_grid_domain_3d>` along {axis_label} must lie in the point-cloud domain"
                f" [{cloud_bounds.lower}, {cloud_bounds.upper}]; got [{grid_bounds.lower}, {grid_bounds.upper}].",
            )
        spans_periodic_axis = point_cloud_domain_3d.periodicity[axis_index] and (grid_bounds == cloud_bounds)
        if uniform_grid_domain_3d.periodicity[axis_index] and not spans_periodic_axis:
            raise ValueError(
                f"`<uniform_grid_domain_3d>` can only be periodic along {axis_label} if the point-cloud domain is,"
                f" and the grid spans all of it.",
            )


##
## === NEAREST CELL
##


def resample_sfield_by_nearest_cell(
    sfield_pointcloud: point_cloud_field_models.ScalarField_PointCloud,
    *,
    uniform_grid_domain_3d: uniform_grid_domain_models.UniformGridDomain_3D,
) -> uniform_grid_field_models.ScalarField_3D:
    """
    Resample a point-cloud scalar field onto a uniform grid; each grid cell takes the value of the
    point-cloud cell nearest its centre.

    On a Voronoi mesh whose positions are the mesh-generating points, this reads the mesh exactly at
    each grid cell centre. Cells smaller than the grid spacing can be missed, so totals such as mass
    are not conserved. The grid may cover a smaller box than the point-cloud domain, which resolves a
    dense region without gridding all of it. The result keeps the name, label, and time of the input.
    """
    sarray_pointcloud = point_cloud_field_models.extract_pointcloud_sarray(
        sfield_pointcloud=sfield_pointcloud,
        param_name="<sfield_pointcloud>",
    )
    uniform_grid_domain_models.ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
    )
    point_cloud_domain_3d = sfield_pointcloud.domain
    _ensure_grid_inside_point_cloud_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        point_cloud_domain_3d=point_cloud_domain_3d,
    )
    sarray_3d = resample_onto_uniform_grid.resample_sarray_by_nearest_cell(
        sarray_pointcloud,
        neighbor_search=point_cloud_domain_3d.neighbor_search,
        cell_centers_3d=uniform_grid_domain_3d.cell_centers,
    )
    return uniform_grid_field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        field_name=sfield_pointcloud.field_name,
        latex_label=sfield_pointcloud.latex_label,
        sim_time=sfield_pointcloud.sim_time,
    )


## } MODULE
