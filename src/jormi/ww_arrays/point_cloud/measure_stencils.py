## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_validation import validate_types

##
## === CONSTANTS
##

_DISTANCE_EPSILON: float = 1e-30

##
## === STENCIL MEASURES
##


def compute_local_spacings(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    num_neighbors: int = 32,
) -> NDArray[numpy.float64]:
    """
    Typical distance `h = n^(-1/3)` between points around each point; shape (num_points,).

    The number density `n` is counted in the sphere that reaches the `num_neighbors`-th nearest
    neighbour. On an even cloud with `N` points in a volume `V`, `h` is close to `(V / N)^(1/3)`.
    """
    validate_types.ensure_finite_int(
        param=num_neighbors,
        param_name="num_neighbors",
        require_positive=True,
    )
    neighbor_distances, _ = neighbor_search.query_own_neighbors(num_neighbors=num_neighbors)
    enclosing_radii = neighbor_distances[:, -1]
    enclosing_volumes = (4.0 / 3.0) * numpy.pi * enclosing_radii**3
    number_densities = num_neighbors / enclosing_volumes
    local_spacings = number_densities**(-1.0 / 3.0)
    return local_spacings


def compute_stencil_offsets(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    k_neighbors: int = 20,
    weight_power: float = 2,
) -> NDArray[numpy.float64]:
    """
    How far the neighbours of each point sit to one side of it, in units of their mean distance;
    shape (num_points,). Zero when they sit symmetrically around the point.

    `k_neighbors` and `weight_power` are those of the WLS gradient in `farray_operators`; the
    offset describes that stencil. It is the centroid of the neighbours, adjusted for how
    their directions spread: neighbours bunched along one axis shift the gradient along it more.

    In 1D, with the default weights, a linear fit to `f(x) = x^2 / 2` at `x = 0` from neighbours at
    `+h` and `-h` gives the exact slope, 0, and the offset is 0; from neighbours at `h` and `2 h`
    it gives `0.75 h`, and the offset is 1. In 3D, the offset times the mean neighbour distance,
    over 2, is exactly the size of the gradient error the fit makes on `f = |x|^2 / 2`. On an even
    random cloud, with the defaults, the median offset is about 0.65.
    """
    validate_types.ensure_finite_int(
        param=k_neighbors,
        param_name="k_neighbors",
        require_positive=True,
    )
    validate_types.ensure_finite_scalar(
        param=weight_power,
        param_name="weight_power",
    )
    neighbor_distances, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=k_neighbors)
    ## shape (num_points, k, num_sdims)
    displacements = neighbor_search.compute_displacements_to_neighbors(neighbor_indices=neighbor_indices)
    floored_distances = numpy.maximum(neighbor_distances, _DISTANCE_EPSILON)
    directions = displacements / floored_distances[..., numpy.newaxis]
    ## the fit weights `d^(-weight_power)`; writing each displacement as `d` times its direction
    ## moves `d^2` onto each neighbour, so the offset counts each by `d^(2 - weight_power)`
    neighbor_weights = floored_distances**(2.0 - weight_power)
    ## weighted sum of the displacements; points from the cell to the side its neighbours favour
    centroid_offsets = numpy.einsum("nk,nki->ni", neighbor_weights, displacements)
    ## how the neighbour directions spread: `sum_k n_k n_k` is `k / 3` times the identity when
    ## they spread evenly, and nearly singular along an axis no neighbour lies along
    direction_spreads = numpy.einsum("nk,nki,nkj->nij", neighbor_weights, directions, directions)
    adjusted_offsets = numpy.linalg.solve(direction_spreads, centroid_offsets[..., numpy.newaxis])[..., 0]
    mean_distances = numpy.mean(neighbor_distances, axis=1)
    stencil_offsets = numpy.linalg.norm(adjusted_offsets, axis=1) / mean_distances
    return stencil_offsets


## } MODULE
