## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray
from scipy.spatial import KDTree as scipy_KDTree

## local
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_arrays, validate_types

##
## === CONSTANTS
##

_DISTANCE_EPSILON: float = 1e-30

##
## === HELPER FUNCTIONS
##


def _ensure_pointcloud_positions_shape(
    *,
    positions: NDArray[Any],
) -> None:
    validate_arrays.ensure_dims(
        array=positions,
        num_dims=2,
        param_name="positions",
    )
    if positions.shape[0] != 3:
        raise ValueError(
            f"`positions` must have shape (3, num_cells); got shape={positions.shape}.",
        )


def _ensure_positions_in_domain(
    *,
    positions: NDArray[Any],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
) -> None:
    """Positions lie in `[lower, upper)` along a periodic axis and in `[lower, upper]` along an open one."""
    validate_types.ensure_sequence(
        param=periodicity,
        param_name="periodicity",
        seq_length=3,
        valid_seq_types=validate_types.RuntimeTypes.Sequences.TupleLike,
        valid_elem_types=validate_types.RuntimeTypes.Booleans.BooleanLike,
    )
    validate_types.ensure_sequence(
        param=domain_bounds,
        param_name="domain_bounds",
        seq_length=3,
        valid_seq_types=validate_types.RuntimeTypes.Sequences.TupleLike,
        valid_elem_types=bounds_types.StrictlyIncreasingBounds,
    )
    for axis_index in range(3):
        axis_bounds = domain_bounds[axis_index]
        axis_positions = positions[axis_index]
        is_below_lower_bound = (axis_positions < axis_bounds.lower)
        if periodicity[axis_index]:
            is_above_upper_bound = (axis_positions >= axis_bounds.upper)
            allowed_interval = f"[{axis_bounds.lower}, {axis_bounds.upper})"
        else:
            is_above_upper_bound = (axis_positions > axis_bounds.upper)
            allowed_interval = f"[{axis_bounds.lower}, {axis_bounds.upper}]"
        if numpy.any(is_below_lower_bound | is_above_upper_bound):
            raise ValueError(
                f"`positions` along axis {axis_index} must lie in {allowed_interval};"
                f" got values in [{axis_positions.min()}, {axis_positions.max()}].",
            )


def _build_kdtree(
    *,
    positions_by_cell: NDArray[numpy.float64],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
) -> scipy_KDTree:
    """Neighbour search that crosses the faces of each periodic axis; scipy reads a `boxsize` entry of 0 as open."""
    lower_corner = numpy.array([_axis_bounds.lower for _axis_bounds in domain_bounds])
    axis_periods: list[float] = []
    for axis_index in range(3):
        axis_bounds = domain_bounds[axis_index]
        if periodicity[axis_index]:
            axis_length = axis_bounds.upper - axis_bounds.lower
            axis_periods.append(axis_length)
        else:
            axis_periods.append(0.0)
    shifted_positions = positions_by_cell - lower_corner
    return scipy_KDTree(
        shifted_positions,
        boxsize=axis_periods,
    )


def _compute_shortest_displacements(
    *,
    displacements: NDArray[numpy.float64],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
) -> NDArray[numpy.float64]:
    """Replace each displacement along a periodic axis with the shortest one to any periodic copy of the neighbour."""
    shortest_displacements = displacements.copy()
    for axis_index in range(3):
        if not periodicity[axis_index]:
            continue
        axis_bounds = domain_bounds[axis_index]
        axis_length = axis_bounds.upper - axis_bounds.lower
        axis_displacements = shortest_displacements[..., axis_index]
        num_axis_lengths = numpy.round(axis_displacements / axis_length)
        shortest_displacements[..., axis_index] = axis_displacements - axis_length * num_axis_lengths
    return shortest_displacements


def _ensure_valid_wls_inputs(
    *,
    positions: NDArray[Any],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
    farray_by_comp: NDArray[Any],
    k_neighbors: int,
    weight_power: float,
    min_distances: NDArray[Any] | None,
) -> None:
    _ensure_pointcloud_positions_shape(positions=positions)
    _ensure_positions_in_domain(
        positions=positions,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
    )
    num_cells = positions.shape[1]
    validate_arrays.ensure_dims(
        array=farray_by_comp,
        num_dims=2,
        param_name="farray_by_comp",
    )
    if farray_by_comp.shape[1] != num_cells:
        raise ValueError(
            f"The farray has {farray_by_comp.shape[1]} cells but `positions` has {num_cells}.",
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
    positions: NDArray[Any],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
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
        positions=positions,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
        farray_by_comp=farray_by_comp,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    positions_by_cell = numpy.asarray(positions, dtype=numpy.float64).T
    values_by_cell = numpy.asarray(farray_by_comp, dtype=numpy.float64).T
    kdtree = _build_kdtree(
        positions_by_cell=positions_by_cell,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
    )
    query_distances, query_indices = kdtree.query(
        kdtree.data,
        k=k_neighbors + 1,
    )
    ## drop the first column (self, distance = 0) and keep only k_neighbors neighbours
    neighbor_distances = numpy.asarray(query_distances, dtype=numpy.float64)[:, 1:]
    neighbor_indices = numpy.asarray(query_indices, dtype=numpy.intp)[:, 1:]
    if min_distances is not None:
        float_min_distances = numpy.asarray(min_distances, dtype=numpy.float64)
        neighbor_distances = numpy.maximum(neighbor_distances, float_min_distances[:, numpy.newaxis])
    ## displacements from each cell to its neighbours, the short way round any periodic axis;
    ## shape (num_cells, k, 3)
    raw_displacements = positions_by_cell[neighbor_indices] - positions_by_cell[:, numpy.newaxis, :]
    shortest_displacements = _compute_shortest_displacements(
        displacements=raw_displacements,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
    )
    ## inverse-distance weights; shape (num_cells, k)
    floored_distances = numpy.maximum(neighbor_distances, _DISTANCE_EPSILON)
    weights = 1.0 / floored_distances**weight_power
    ## normal equations matrix M_ij = sum_k w_k dx_ki dx_kj; shape (num_cells, 3, 3)
    normal_matrix = numpy.einsum("nk,nki,nkj->nij", weights, shortest_displacements, shortest_displacements)
    ## value differences to each neighbour; shape (num_cells, k, num_comps)
    value_differences = values_by_cell[neighbor_indices] - values_by_cell[:, numpy.newaxis, :]
    ## right-hand side sum_k w_k dx_ki (f_k - f_0); shape (num_cells, 3, num_comps)
    right_hand_side = numpy.einsum("nk,nki,nkm->nim", weights, shortest_displacements, value_differences)
    gradient_by_cell = numpy.linalg.solve(normal_matrix, right_hand_side)
    return numpy.ascontiguousarray(gradient_by_cell.transpose(2, 1, 0))


##
## === GRADIENT OPERATORS
##


def compute_sarray_grad(
    sarray_pointcloud: NDArray[Any],
    *,
    positions: NDArray[Any],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
    k_neighbors: int = 20,
    weight_power: float = 2,
    min_distances: NDArray[Any] | None = None,
) -> NDArray[numpy.float64]:
    """
    Gradient of a point-cloud scalar array by weighted least squares (WLS).

    Each cell fits a linear model to its `k_neighbors` nearest neighbours, weighted by
    `1 / d^weight_power`. `positions` has shape (3, num_cells) and `sarray_pointcloud` has
    shape (num_cells,). Returns shape (3, num_cells) with `grad[i] = d_i f`.

    `periodicity` and `domain_bounds` describe the domain, one entry per axis, as on a
    `PointCloudDomain`. Neighbours along a periodic axis are found across the boundary
    and displacements to them take the short way round; positions must lie in
    `[lower, upper)`. Positions along an open axis must lie in `[lower, upper]`.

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
        positions=positions,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
        farray_by_comp=farray_by_comp,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    return gradient_by_comp[0]


def compute_varray_grad(
    varray_pointcloud: NDArray[Any],
    *,
    positions: NDArray[Any],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
    k_neighbors: int = 20,
    weight_power: float = 2,
    min_distances: NDArray[Any] | None = None,
) -> NDArray[numpy.float64]:
    """
    Gradient of a point-cloud vector array by weighted least squares (WLS).

    `varray_pointcloud` has shape (3, num_cells). Returns shape (3, 3, num_cells) with
    `grad[comp_j, grad_i] = d_i v_j`, matching the uniform-grid `compute_varray_grad`.
    The fit, the domain and `min_distances` are as in `compute_sarray_grad`.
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
        positions=positions,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
        farray_by_comp=varray_pointcloud,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )


def find_floored_cells(
    *,
    positions: NDArray[Any],
    periodicity: tuple[bool, ...],
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...],
    min_distances: NDArray[Any],
) -> NDArray[numpy.bool_]:
    """
    Mask of cells whose nearest neighbour sits closer than `min_distances`, so the WLS floor
    engages. The domain is as in `compute_sarray_grad`.
    """
    _ensure_pointcloud_positions_shape(positions=positions)
    _ensure_positions_in_domain(
        positions=positions,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
    )
    validate_arrays.ensure_shape(
        min_distances,
        expected_shape=(positions.shape[1], ),
        param_name="min_distances",
    )
    positions_by_cell = numpy.asarray(positions, dtype=numpy.float64).T
    kdtree = _build_kdtree(
        positions_by_cell=positions_by_cell,
        periodicity=periodicity,
        domain_bounds=domain_bounds,
    )
    neighbor_distances, _ = kdtree.query(
        kdtree.data,
        k=2,
    )
    nearest_distances = neighbor_distances[:, 1]
    float_min_distances = numpy.asarray(min_distances, dtype=numpy.float64)
    cell_is_floored = (nearest_distances < float_min_distances)
    return cell_is_floored


## } MODULE
