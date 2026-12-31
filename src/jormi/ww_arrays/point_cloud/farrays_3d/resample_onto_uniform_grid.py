## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_arrays, validate_types

## local
from jormi.ww_arrays.point_cloud import search_neighbors

##
## === HELPER FUNCTIONS
##


def _ensure_valid_resample_inputs(
    *,
    sarray_pointcloud: NDArray[Any],
    neighbor_search: search_neighbors.NeighborSearch,
    cell_centers_3d: tuple[NDArray[Any], NDArray[Any], NDArray[Any]],
) -> None:
    validate_types.ensure_type(
        param=neighbor_search,
        valid_types=search_neighbors.NeighborSearch,
        param_name="neighbor_search",
    )
    validate_arrays.ensure_shape(
        sarray_pointcloud,
        expected_shape=(neighbor_search.num_points, ),
        param_name="sarray_pointcloud",
    )
    validate_types.ensure_sequence(
        param=cell_centers_3d,
        param_name="cell_centers_3d",
        seq_length=3,
        valid_seq_types=validate_types.RuntimeTypes.Sequences.TupleLike,
        valid_elem_types=numpy.ndarray,
    )
    for axis_index, axis_cell_centers in enumerate(cell_centers_3d):
        validate_arrays.ensure_1d(
            axis_cell_centers,
            param_name=f"cell_centers_3d[{axis_index}]",
        )


##
## === NEAREST CELL
##


def resample_sarray_by_nearest_cell(
    sarray_pointcloud: NDArray[Any],
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    cell_centers_3d: tuple[NDArray[Any], NDArray[Any], NDArray[Any]],
) -> NDArray[Any]:
    """
    Give each grid cell the value of the point-cloud cell nearest its centre.

    `sarray_pointcloud` has shape (num_cells,), and `neighbor_search` holds the cell positions and
    the domain they lie in; the nearest cell is found across each periodic face. `cell_centers_3d`
    holds the grid cell centres along each axis, inside that domain. The result has one value per
    grid cell, shape (num_x0_cells, num_x1_cells, num_x2_cells), and the dtype of `sarray_pointcloud`.
    """
    _ensure_valid_resample_inputs(
        sarray_pointcloud=sarray_pointcloud,
        neighbor_search=neighbor_search,
        cell_centers_3d=cell_centers_3d,
    )
    x0_centers, x1_centers, x2_centers = cell_centers_3d
    plane_shape = (x1_centers.size, x2_centers.size)
    x1_plane_centers, x2_plane_centers = numpy.meshgrid(
        x1_centers,
        x2_centers,
        indexing="ij",
    )
    sarray_3d = numpy.empty(
        (x0_centers.size, *plane_shape),
        dtype=sarray_pointcloud.dtype,
    )
    ## one plane at a time, since the search needs about 100 bytes per grid cell
    for x0_index, x0_center in enumerate(x0_centers):
        plane_positions = numpy.stack(
            [
                numpy.full(x1_plane_centers.size, x0_center),
                x1_plane_centers.ravel(),
                x2_plane_centers.ravel(),
            ],
        )
        _, nearest_indices = neighbor_search.query_nearest(
            query_positions=plane_positions,
            num_neighbors=1,
        )
        sarray_3d[x0_index] = sarray_pointcloud[nearest_indices[:, 0]].reshape(plane_shape)
    return sarray_3d


## } MODULE
