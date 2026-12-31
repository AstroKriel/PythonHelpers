## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from functools import cached_property
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray
from scipy.spatial import KDTree as scipy_KDTree

## personal
from heimdall import (
    bounds_types,
    validate_arrays,
    validate_types,
)

## local
from jormi.ww_arrays.point_cloud import validate_positions

##
## === NEIGHBOUR SEARCH
##


@dataclass(frozen=True)
class NeighborSearch:
    """
    Nearest-neighbour search over a point cloud, across the faces of each periodic axis.

    The search tree is built once, on first use. Neighbours along a periodic axis are found
    across the boundary, and displacements to them take the short way round.

    Fields
    ---
    - `positions`:
        Point positions; shape (num_sdims, num_points). Along a periodic axis they lie in
        `[lower, upper)`, and along an open one in `[lower, upper]`.

    - `periodicity`:
        Per-axis periodicity flags; one per axis.

    - `domain_bounds`:
        Per-axis bounds of the domain; one per axis.
    """

    positions: NDArray[Any]
    periodicity: tuple[bool, ...]
    domain_bounds: tuple[bounds_types.StrictlyIncreasingBounds, ...]

    def __post_init__(
        self,
    ) -> None:
        validate_positions.ensure_positions_in_domain(
            positions=self.positions,
            periodicity=self.periodicity,
            domain_bounds=self.domain_bounds,
            param_name="positions",
        )

    @property
    def num_sdims(
        self,
    ) -> int:
        return int(self.positions.shape[0])

    @property
    def num_points(
        self,
    ) -> int:
        return int(self.positions.shape[1])

    @cached_property
    def _lower_corner(
        self,
    ) -> NDArray[numpy.float64]:
        return numpy.array([_axis_bounds.lower for _axis_bounds in self.domain_bounds])

    @cached_property
    def _axis_periods(
        self,
    ) -> NDArray[numpy.float64]:
        """Length of each periodic axis, and 0 for an open one, which scipy reads as open."""
        axis_periods = numpy.zeros(self.num_sdims)
        for axis_index in range(self.num_sdims):
            if self.periodicity[axis_index]:
                axis_bounds = self.domain_bounds[axis_index]
                axis_periods[axis_index] = axis_bounds.upper - axis_bounds.lower
        return axis_periods

    @cached_property
    def _kdtree(
        self,
    ) -> scipy_KDTree:
        """Tree over positions measured from the lower corner, since scipy wraps a periodic axis over `[0, period)`."""
        shifted_positions = numpy.asarray(self.positions, dtype=numpy.float64).T - self._lower_corner
        return scipy_KDTree(
            shifted_positions,
            boxsize=self._axis_periods,
        )

    def _ensure_num_neighbors(
        self,
        *,
        num_neighbors: int,
        max_num_neighbors: int,
    ) -> None:
        validate_types.ensure_finite_int(
            param=num_neighbors,
            param_name="num_neighbors",
            require_positive=True,
        )
        if num_neighbors > max_num_neighbors:
            raise ValueError(f"`num_neighbors` must be at most {max_num_neighbors}; got {num_neighbors}.")

    def query_nearest(
        self,
        *,
        query_positions: NDArray[Any],
        num_neighbors: int,
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.intp]]:
        """
        Distances to, and indices of, the `num_neighbors` points nearest each query position.

        `query_positions` has shape (num_sdims, num_queries) and lies in the domain. Both results
        have shape (num_queries, num_neighbors), nearest first.
        """
        validate_positions.ensure_positions_in_domain(
            positions=query_positions,
            periodicity=self.periodicity,
            domain_bounds=self.domain_bounds,
            param_name="query_positions",
        )
        self._ensure_num_neighbors(
            num_neighbors=num_neighbors,
            max_num_neighbors=self.num_points,
        )
        shifted_query_positions = numpy.asarray(query_positions, dtype=numpy.float64).T - self._lower_corner
        query_distances, query_indices = self._kdtree.query(
            shifted_query_positions,
            k=num_neighbors,
        )
        ## scipy drops the neighbour axis when `k` is 1
        results_shape = (shifted_query_positions.shape[0], num_neighbors)
        neighbor_distances = numpy.reshape(numpy.asarray(query_distances, dtype=numpy.float64), results_shape)
        neighbor_indices = numpy.reshape(numpy.asarray(query_indices, dtype=numpy.intp), results_shape)
        return neighbor_distances, neighbor_indices

    def query_own_neighbors(
        self,
        *,
        num_neighbors: int,
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.intp]]:
        """
        Distances to, and indices of, the `num_neighbors` points nearest each point, leaving the
        point itself out. Both results have shape (num_points, num_neighbors), nearest first.
        """
        self._ensure_num_neighbors(
            num_neighbors=num_neighbors,
            max_num_neighbors=self.num_points - 1,
        )
        ## the nearest point to each point is itself, at distance 0
        query_distances, query_indices = self._kdtree.query(
            self._kdtree.data,
            k=num_neighbors + 1,
        )
        neighbor_distances = numpy.asarray(query_distances, dtype=numpy.float64)[:, 1:]
        neighbor_indices = numpy.asarray(query_indices, dtype=numpy.intp)[:, 1:]
        return neighbor_distances, neighbor_indices

    def compute_local_spacings(
        self,
        *,
        num_neighbors: int = 32,
    ) -> NDArray[numpy.float64]:
        """
        Spacing between points around each point, the point-cloud form of a grid
        spacing; shape (num_points,). It is `n_i^(-1/3)`, with the number density `n_i` counted in
        the sphere that reaches the `num_neighbors`-th nearest neighbour, so on an even cloud of
        `N` points in a volume `V` it is close to `(V / N)^(1/3)`.
        """
        neighbor_distances, _ = self.query_own_neighbors(num_neighbors=num_neighbors)
        enclosing_radii = neighbor_distances[:, -1]
        enclosing_volumes = (4.0 / 3.0) * numpy.pi * enclosing_radii**3
        number_densities = num_neighbors / enclosing_volumes
        local_spacings = number_densities**(-1.0 / 3.0)
        return local_spacings

    def compute_displacements_to_neighbors(
        self,
        *,
        neighbor_indices: NDArray[numpy.intp],
        point_indices: NDArray[numpy.intp] | None = None,
    ) -> NDArray[numpy.float64]:
        """
        Displacement from each point to each of its neighbours, the short way round any periodic
        axis. Row `n` of `neighbor_indices` (shape (num_rows, num_neighbors)) holds the neighbours
        of point `point_indices[n]`; without `point_indices`, row `n` belongs to point `n` and
        there is one row per point. The result has shape (num_rows, num_neighbors, num_sdims).
        """
        validate_arrays.ensure_dims(
            array=neighbor_indices,
            num_dims=2,
            param_name="neighbor_indices",
        )
        if point_indices is None:
            if neighbor_indices.shape[0] != self.num_points:
                raise ValueError(
                    f"`neighbor_indices` must have one row per point ({self.num_points}); got {neighbor_indices.shape[0]}.",
                )
            point_indices = numpy.arange(self.num_points)
        validate_arrays.ensure_shape(
            point_indices,
            expected_shape=(neighbor_indices.shape[0], ),
            param_name="point_indices",
        )
        positions_by_point = numpy.asarray(self.positions, dtype=numpy.float64).T
        displacements = positions_by_point[neighbor_indices] - positions_by_point[
            point_indices,
            numpy.newaxis,
            :,
        ]
        for axis_index in range(self.num_sdims):
            if self.periodicity[axis_index]:
                axis_period = self._axis_periods[axis_index]
                axis_displacements = displacements[..., axis_index]
                num_axis_periods = numpy.round(axis_displacements / axis_period)
                displacements[..., axis_index] = axis_displacements - axis_period * num_axis_periods
        return displacements


## } MODULE
