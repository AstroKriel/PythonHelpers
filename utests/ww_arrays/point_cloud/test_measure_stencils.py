## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays.point_cloud import measure_stencils, search_neighbors
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_types import bounds_types

##
## === CONSTANTS
##

_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
_UNIT_CUBE_BOUNDS = (_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS)

##
## === HELPER FUNCTIONS
##


def make_random_search(
    *,
    num_points: int,
    is_periodic: bool,
) -> search_neighbors.NeighborSearch:
    random_generator = numpy.random.default_rng(seed=0)
    positions = random_generator.uniform(
        low=0.0,
        high=1.0,
        size=(3, num_points),
    )
    return search_neighbors.NeighborSearch(
        positions=positions,
        periodicity=(is_periodic, is_periodic, is_periodic),
        domain_bounds=_UNIT_CUBE_BOUNDS,
    )


##
## === TEST SUITES
##


class TestMeasureStencils_LocalSpacings(unittest.TestCase):

    def test_even_cloud_spacing_matches_volume_per_point(
        self,
    ):
        num_points = 20_000
        neighbor_search = make_random_search(
            num_points=num_points,
            is_periodic=True,
        )
        local_spacings = measure_stencils.compute_local_spacings(neighbor_search=neighbor_search)
        expected_spacing = (1.0 / num_points)**(1.0 / 3.0)
        median_ratio = float(numpy.median(local_spacings)) / expected_spacing
        self.assertGreater(median_ratio, 0.95)
        self.assertLess(median_ratio, 1.05)


class TestMeasureStencils_StencilOffsets(unittest.TestCase):

    def test_lattice_face_neighbors_have_zero_offset(
        self,
    ):
        num_points_per_axis = 6
        axis_positions = (numpy.arange(num_points_per_axis) + 0.5) / num_points_per_axis
        lattice_positions = numpy.stack(
            numpy.meshgrid(axis_positions, axis_positions, axis_positions, indexing="ij"),
        ).reshape(3, -1)
        neighbor_search = search_neighbors.NeighborSearch(
            positions=lattice_positions,
            periodicity=(True, True, True),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        stencil_offsets = measure_stencils.compute_stencil_offsets(
            neighbor_search=neighbor_search,
            k_neighbors=6,
        )
        numpy.testing.assert_allclose(
            stencil_offsets,
            0.0,
            atol=1e-12,
        )

    def test_offset_sets_the_gradient_error_on_a_paraboloid(
        self,
    ):
        k_neighbors = 20
        weight_power = 3.0
        neighbor_search = make_random_search(
            num_points=2_000,
            is_periodic=False,
        )
        positions = neighbor_search.positions
        ## `f = |x|^2 / 2`, whose exact gradient is the position itself
        f_sarray = 0.5 * numpy.sum(positions**2, axis=0)
        wls_gradient = farray_operators.compute_sarray_grad(
            f_sarray,
            neighbor_search=neighbor_search,
            k_neighbors=k_neighbors,
            weight_power=weight_power,
        )
        gradient_error_magnitudes = numpy.linalg.norm(wls_gradient.gradient - positions, axis=0)
        stencil_offsets = measure_stencils.compute_stencil_offsets(
            neighbor_search=neighbor_search,
            k_neighbors=k_neighbors,
            weight_power=weight_power,
        )
        neighbor_distances, _ = neighbor_search.query_own_neighbors(num_neighbors=k_neighbors)
        mean_distances = numpy.mean(neighbor_distances, axis=1)
        numpy.testing.assert_allclose(
            0.5 * stencil_offsets * mean_distances,
            gradient_error_magnitudes,
            rtol=1e-8,
        )

    def test_even_cloud_median_offset(
        self,
    ):
        neighbor_search = make_random_search(
            num_points=20_000,
            is_periodic=True,
        )
        stencil_offsets = measure_stencils.compute_stencil_offsets(neighbor_search=neighbor_search)
        median_offset = float(numpy.median(stencil_offsets))
        self.assertGreater(median_offset, 0.55)
        self.assertLess(median_offset, 0.75)


## } U-TEST
