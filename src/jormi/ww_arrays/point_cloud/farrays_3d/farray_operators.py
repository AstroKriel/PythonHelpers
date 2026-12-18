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
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_validation import validate_arrays, validate_types

##
## === CONSTANTS
##

_DISTANCE_EPSILON: float = 1e-30

##
## === HELPER FUNCTIONS
##


def _ensure_3d_neighbor_search(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
) -> None:
    validate_types.ensure_type(
        param=neighbor_search,
        valid_types=search_neighbors.NeighborSearch,
        param_name="neighbor_search",
    )
    if neighbor_search.num_sdims != 3:
        raise ValueError(
            f"`neighbor_search` must search a 3D cloud; got {neighbor_search.num_sdims} dimensions.",
        )


def _ensure_valid_wls_inputs(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    farray_by_comp: NDArray[Any],
    k_neighbors: int,
    weight_power: float,
    min_distances: NDArray[Any] | None,
) -> None:
    _ensure_3d_neighbor_search(neighbor_search=neighbor_search)
    num_cells = neighbor_search.num_points
    validate_arrays.ensure_dims(
        array=farray_by_comp,
        num_dims=2,
        param_name="farray_by_comp",
    )
    if farray_by_comp.shape[1] != num_cells:
        raise ValueError(
            f"the farray has {farray_by_comp.shape[1]} cells but `neighbor_search` has {num_cells}.",
        )
    validate_types.ensure_finite_int(
        param=k_neighbors,
        param_name="k_neighbors",
        require_positive=True,
    )
    if (k_neighbors < 3) or (k_neighbors >= num_cells):
        raise ValueError(
            f"`k_neighbors` must lie in [3, num_cells - 1] = [3, {num_cells - 1}]; got {k_neighbors}.",
        )
    validate_types.ensure_finite_scalar(
        param=weight_power,
        param_name="weight_power",
    )
    if min_distances is not None:
        validate_arrays.ensure_shape(
            min_distances,
            expected_shape=(num_cells, ),
            param_name="min_distances",
        )


def _solve_wls_gradients(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    farray_by_comp: NDArray[Any],
    k_neighbors: int,
    weight_power: float,
    min_distances: NDArray[Any] | None,
) -> NDArray[numpy.float64]:
    """
    Fit a local linear model to each component over the `k_neighbors` nearest neighbours.

    `farray_by_comp` has shape (num_comps, num_cells). Returns shape (num_comps, 3, num_cells);
    `result[comp_j, grad_i, cell] = d_i f_j`.
    """
    _ensure_valid_wls_inputs(
        neighbor_search=neighbor_search,
        farray_by_comp=farray_by_comp,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    values_by_cell = numpy.asarray(farray_by_comp, dtype=numpy.float64).T
    neighbor_distances, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=k_neighbors)
    if min_distances is not None:
        float_min_distances = numpy.asarray(min_distances, dtype=numpy.float64)
        neighbor_distances = numpy.maximum(neighbor_distances, float_min_distances[:, numpy.newaxis])
    ## displacements from each cell to its neighbours, the short way round any periodic axis;
    ## shape (num_cells, k, 3)
    displacements = neighbor_search.compute_displacements_to_neighbors(neighbor_indices=neighbor_indices)
    ## inverse-distance weights; shape (num_cells, k)
    floored_distances = numpy.maximum(neighbor_distances, _DISTANCE_EPSILON)
    weights = 1.0 / floored_distances**weight_power
    ## normal equations matrix M_ij = sum_k w_k dx_ki dx_kj; shape (num_cells, 3, 3)
    normal_matrix = numpy.einsum("nk,nki,nkj->nij", weights, displacements, displacements)
    ## value differences to each neighbour; shape (num_cells, k, num_comps)
    value_differences = values_by_cell[neighbor_indices] - values_by_cell[:, numpy.newaxis, :]
    ## right-hand side sum_k w_k dx_ki (f_k - f_0); shape (num_cells, 3, num_comps)
    right_hand_side = numpy.einsum("nk,nki,nkm->nim", weights, displacements, value_differences)
    gradient_by_cell = numpy.linalg.solve(normal_matrix, right_hand_side)
    return numpy.ascontiguousarray(gradient_by_cell.transpose(2, 1, 0))


##
## === GRADIENT OPERATORS
##


def compute_sarray_grad(
    sarray_pointcloud: NDArray[Any],
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    k_neighbors: int = 20,
    weight_power: float = 2,
    min_distances: NDArray[Any] | None = None,
) -> NDArray[numpy.float64]:
    """
    Gradient of a point-cloud scalar array by weighted least squares (WLS).

    Each cell fits a linear model to its `k_neighbors` nearest neighbours, weighted by
    `1 / d^weight_power`. `neighbor_search` holds the cell positions and the domain they lie in;
    neighbours along a periodic axis are found across the boundary, and displacements to them
    take the short way round. `sarray_pointcloud` has shape (num_cells,). Returns shape
    (3, num_cells) with `grad[i] = d_i f`.

    `min_distances` (shape (num_cells,)) floors each neighbour distance used in the weights.
    It guards against near-coincident cells, where a modest value difference over a
    near-zero separation would read as an enormous gradient. A natural choice is a fraction
    of each cell size; the cell size of a `PointCloudDomain` is `volumes ** (1 / 3)`.
    """
    validate_arrays.ensure_1d(
        sarray_pointcloud,
        param_name="sarray_pointcloud",
    )
    farray_by_comp = sarray_pointcloud[numpy.newaxis, :]
    gradient_by_comp = _solve_wls_gradients(
        neighbor_search=neighbor_search,
        farray_by_comp=farray_by_comp,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    return gradient_by_comp[0]


def compute_varray_grad(
    varray_pointcloud: NDArray[Any],
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    k_neighbors: int = 20,
    weight_power: float = 2,
    min_distances: NDArray[Any] | None = None,
) -> NDArray[numpy.float64]:
    """
    Gradient of a point-cloud vector array by weighted least squares (WLS).

    `varray_pointcloud` has shape (3, num_cells). Returns shape (3, 3, num_cells) with
    `grad[comp_j, grad_i] = d_i v_j`, matching the uniform-grid `compute_varray_grad`.
    The fit, `neighbor_search` and `min_distances` are as in `compute_sarray_grad`.
    """
    validate_arrays.ensure_dims(
        array=varray_pointcloud,
        num_dims=2,
        param_name="varray_pointcloud",
    )
    if varray_pointcloud.shape[0] != 3:
        raise ValueError(
            f"`varray_pointcloud` must have shape (3, num_cells); got shape={varray_pointcloud.shape}.",
        )
    return _solve_wls_gradients(
        neighbor_search=neighbor_search,
        farray_by_comp=varray_pointcloud,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )


def find_floored_cells(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    min_distances: NDArray[Any],
) -> NDArray[numpy.bool_]:
    """
    Mask of cells whose nearest neighbour sits closer than `min_distances`, so the WLS floor
    engages. `neighbor_search` is as in `compute_sarray_grad`.
    """
    _ensure_3d_neighbor_search(neighbor_search=neighbor_search)
    validate_arrays.ensure_shape(
        min_distances,
        expected_shape=(neighbor_search.num_points, ),
        param_name="min_distances",
    )
    neighbor_distances, _ = neighbor_search.query_own_neighbors(num_neighbors=1)
    nearest_distances = neighbor_distances[:, 0]
    float_min_distances = numpy.asarray(min_distances, dtype=numpy.float64)
    cell_is_floored = (nearest_distances < float_min_distances)
    return cell_is_floored


## } MODULE
