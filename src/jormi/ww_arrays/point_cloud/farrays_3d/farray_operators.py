## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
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
## the quadratic fit has 9 unknowns; one more neighbour leaves a residual to judge it by
_MIN_K_NEIGHBORS: int = 10
## cells fitted at once; bounds the (cells, k, 9) work arrays to tens of MB
_CELLS_PER_CHUNK: int = 100_000
## relative ridge on the quadratic normal matrix, so a degenerate stencil cannot make the solve fail
_QUADRATIC_RIDGE: float = 1e-12

##
## === RESULT TYPES
##


@dataclass(frozen=True)
class WLSGradient:
    """
    A WLS gradient with its estimated error.

    Fields
    ---
    - `gradient`:
        The gradient from the linear fit.

    - `estimated_error`:
        Linear-fit gradient minus quadratic-fit gradient, same shape as `gradient`. It is the
        part of the linear gradient that comes from the curvature of the field; for a field with
        constant second derivatives it is the exact error.

    - `unresolved_fraction`:
        Per cell and field component, the fraction of the weighted squared differences to the
        neighbours that the quadratic fit leaves unexplained: near 0 where the field is smooth
        over the stencil, large where it changes within it (a jump, noise). Where it is large,
        `estimated_error` is not reliable either.
    """

    gradient: NDArray[numpy.float64]
    estimated_error: NDArray[numpy.float64]
    unresolved_fraction: NDArray[numpy.float64]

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
    if (k_neighbors < _MIN_K_NEIGHBORS) or (k_neighbors >= num_cells):
        raise ValueError(
            f"`k_neighbors` must lie in [{_MIN_K_NEIGHBORS}, num_cells - 1] = [{_MIN_K_NEIGHBORS}, {num_cells - 1}];"
            f" got {k_neighbors}.",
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


def _compute_quadratic_basis(
    scaled_displacements: NDArray[numpy.float64],
) -> NDArray[numpy.float64]:
    """Linear then quadratic terms of each displacement; shape (cells, k, 9)."""
    x0_parts = scaled_displacements[..., 0]
    x1_parts = scaled_displacements[..., 1]
    x2_parts = scaled_displacements[..., 2]
    quadratic_basis = numpy.stack(
        [
            x0_parts,
            x1_parts,
            x2_parts,
            0.5 * x0_parts * x0_parts,
            0.5 * x1_parts * x1_parts,
            0.5 * x2_parts * x2_parts,
            x0_parts * x1_parts,
            x0_parts * x2_parts,
            x1_parts * x2_parts,
        ],
        axis=-1,
    )
    return quadratic_basis


def _fit_chunk(
    *,
    weights: NDArray[numpy.float64],
    displacements: NDArray[numpy.float64],
    value_differences: NDArray[numpy.float64],
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64], NDArray[numpy.float64]]:
    """
    Linear and quadratic WLS fits for one chunk of cells.

    Shapes in: weights (cells, k), displacements (cells, k, 3), value_differences (cells, k, comps).
    Returns the linear gradient and the quadratic gradient, each (cells, 3, comps), and the
    unresolved fraction (cells, comps).
    """
    ## normal equations M_ij = sum_k w_k dx_ki dx_kj; shape (cells, 3, 3)
    linear_matrix = numpy.einsum("nk,nki,nkj->nij", weights, displacements, displacements)
    ## right-hand side sum_k w_k dx_ki (f_k - f_0); shape (cells, 3, comps)
    linear_right_side = numpy.einsum("nk,nki,nkm->nim", weights, displacements, value_differences)
    linear_gradient = numpy.linalg.solve(linear_matrix, linear_right_side)
    ## the quadratic fit works in units of each stencil size, so its linear and quadratic
    ## columns are of similar size and the solve stays well conditioned
    distances = numpy.linalg.norm(displacements, axis=-1)
    stencil_sizes = numpy.mean(distances, axis=1)
    scaled_displacements = displacements / stencil_sizes[:, numpy.newaxis, numpy.newaxis]
    quadratic_basis = _compute_quadratic_basis(scaled_displacements)
    quadratic_matrix = numpy.einsum("nk,nki,nkj->nij", weights, quadratic_basis, quadratic_basis)
    matrix_traces = numpy.trace(quadratic_matrix, axis1=1, axis2=2)
    ridge = _QUADRATIC_RIDGE * matrix_traces / quadratic_basis.shape[-1]
    quadratic_matrix = quadratic_matrix + ridge[:, numpy.newaxis, numpy.newaxis] * numpy.eye(quadratic_basis.shape[-1])
    quadratic_right_side = numpy.einsum("nk,nki,nkm->nim", weights, quadratic_basis, value_differences)
    quadratic_coefficients = numpy.linalg.solve(quadratic_matrix, quadratic_right_side)
    quadratic_gradient = quadratic_coefficients[:, :3, :] / stencil_sizes[:, numpy.newaxis, numpy.newaxis]
    ## unresolved fraction: weighted squared residuals over weighted squared differences
    fitted_differences = numpy.einsum("nki,nim->nkm", quadratic_basis, quadratic_coefficients)
    residuals = value_differences - fitted_differences
    residual_sums = numpy.einsum("nk,nkm->nm", weights, residuals**2)
    difference_sums = numpy.einsum("nk,nkm->nm", weights, value_differences**2)
    differences_are_nonzero = (difference_sums > 0.0)
    unresolved_fraction = numpy.divide(
        residual_sums,
        difference_sums,
        out=numpy.zeros_like(residual_sums),
        where=differences_are_nonzero,
    )
    return linear_gradient, quadratic_gradient, unresolved_fraction


def _solve_wls_gradients(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    farray_by_comp: NDArray[Any],
    k_neighbors: int,
    weight_power: float,
    min_distances: NDArray[Any] | None,
) -> WLSGradient:
    """
    Fit local linear and quadratic models to each component over the `k_neighbors` nearest neighbours.

    `farray_by_comp` has shape (num_comps, num_cells). The gradient and its estimated error have
    shape (num_comps, 3, num_cells), with `gradient[comp_j, grad_i, cell] = d_i f_j`; the
    unresolved fraction has shape (num_comps, num_cells).
    """
    _ensure_valid_wls_inputs(
        neighbor_search=neighbor_search,
        farray_by_comp=farray_by_comp,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    values_by_cell = numpy.asarray(farray_by_comp, dtype=numpy.float64).T
    num_cells, num_comps = values_by_cell.shape
    neighbor_distances, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=k_neighbors)
    if min_distances is not None:
        float_min_distances = numpy.asarray(min_distances, dtype=numpy.float64)
        neighbor_distances = numpy.maximum(neighbor_distances, float_min_distances[:, numpy.newaxis])
    ## inverse-distance weights; shape (num_cells, k)
    floored_distances = numpy.maximum(neighbor_distances, _DISTANCE_EPSILON)
    weights = numpy.asarray(1.0 / floored_distances**weight_power, dtype=numpy.float64)
    linear_gradient_by_cell = numpy.empty((num_cells, 3, num_comps))
    quadratic_gradient_by_cell = numpy.empty((num_cells, 3, num_comps))
    unresolved_fraction_by_cell = numpy.empty((num_cells, num_comps))
    for chunk_start in range(0, num_cells, _CELLS_PER_CHUNK):
        chunk = slice(chunk_start, min(chunk_start + _CELLS_PER_CHUNK, num_cells))
        chunk_neighbor_indices = neighbor_indices[chunk]
        ## displacements from each cell to its neighbours, the short way round any periodic axis;
        ## shape (cells, k, 3)
        chunk_displacements = neighbor_search.compute_displacements_to_neighbors(
            neighbor_indices=chunk_neighbor_indices,
            point_indices=numpy.arange(chunk.start, chunk.stop),
        ).astype(numpy.float64)
        ## value differences to each neighbour; shape (cells, k, num_comps)
        chunk_value_differences = values_by_cell[chunk_neighbor_indices] - values_by_cell[chunk, numpy.newaxis, :]
        chunk_linear, chunk_quadratic, chunk_unresolved = _fit_chunk(
            weights=weights[chunk],
            displacements=chunk_displacements,
            value_differences=chunk_value_differences,
        )
        linear_gradient_by_cell[chunk] = chunk_linear
        quadratic_gradient_by_cell[chunk] = chunk_quadratic
        unresolved_fraction_by_cell[chunk] = chunk_unresolved
    gradient = numpy.ascontiguousarray(linear_gradient_by_cell.transpose(2, 1, 0))
    estimated_error = numpy.ascontiguousarray((linear_gradient_by_cell - quadratic_gradient_by_cell).transpose(2, 1, 0))
    unresolved_fraction = numpy.ascontiguousarray(unresolved_fraction_by_cell.T)
    wls_gradient = WLSGradient(
        gradient=gradient,
        estimated_error=estimated_error,
        unresolved_fraction=unresolved_fraction,
    )
    return wls_gradient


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
) -> WLSGradient:
    """
    Gradient of a point-cloud scalar array by weighted least squares (WLS), with its estimated error.

    Each cell fits a linear model to its `k_neighbors` nearest neighbours, weighted by
    `1 / d^weight_power`. `neighbor_search` holds the cell positions and the domain they lie in;
    neighbours along a periodic axis are found across the boundary, and displacements to them
    take the short way round. `sarray_pointcloud` has shape (num_cells,). The returned gradient
    and estimated error have shape (3, num_cells) with `gradient[i] = d_i f`; the unresolved
    fraction has shape (num_cells,). A quadratic fit over the same neighbours gives the error
    estimate (see `WLSGradient`), so `k_neighbors` must be at least 10.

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
    wls_gradient_by_comp = _solve_wls_gradients(
        neighbor_search=neighbor_search,
        farray_by_comp=farray_by_comp,
        k_neighbors=k_neighbors,
        weight_power=weight_power,
        min_distances=min_distances,
    )
    wls_gradient = WLSGradient(
        gradient=wls_gradient_by_comp.gradient[0],
        estimated_error=wls_gradient_by_comp.estimated_error[0],
        unresolved_fraction=wls_gradient_by_comp.unresolved_fraction[0],
    )
    return wls_gradient


def compute_varray_grad(
    varray_pointcloud: NDArray[Any],
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    k_neighbors: int = 20,
    weight_power: float = 2,
    min_distances: NDArray[Any] | None = None,
) -> WLSGradient:
    """
    Gradient of a point-cloud vector array by weighted least squares (WLS), with its estimated error.

    `varray_pointcloud` has shape (3, num_cells). The returned gradient and estimated error have
    shape (3, 3, num_cells) with `gradient[comp_j, grad_i] = d_i v_j`, matching the uniform-grid
    `compute_varray_grad`; the unresolved fraction has shape (3, num_cells), one per component.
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
