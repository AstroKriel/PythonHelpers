## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal
from heimdall import bounds_types

## local
from jormi.ww_arrays.point_cloud import search_neighbors

##
## === CONSTANTS
##

_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
_UNIT_CUBE_BOUNDS = (_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS)
## three points on the x0 axis: two near opposite faces, one in the middle
_FACE_POSITIONS = numpy.array([
    [0.05, 0.5, 0.95],
    [0.5, 0.5, 0.5],
    [0.5, 0.5, 0.5],
])

##
## === TEST SUITES
##


class TestNeighborSearch_Periodicity(unittest.TestCase):

    def test_periodic_axis_finds_the_neighbour_across_the_face(
        self,
    ):
        neighbor_search = search_neighbors.NeighborSearch(
            positions=_FACE_POSITIONS,
            periodicity=(True, False, False),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        neighbor_distances, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=1)
        self.assertEqual(int(neighbor_indices[0, 0]), 2)
        self.assertAlmostEqual(float(neighbor_distances[0, 0]), 0.1)

    def test_open_axis_does_not_wrap(
        self,
    ):
        neighbor_search = search_neighbors.NeighborSearch(
            positions=_FACE_POSITIONS,
            periodicity=(False, False, False),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        neighbor_distances, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=1)
        self.assertEqual(int(neighbor_indices[0, 0]), 1)
        self.assertAlmostEqual(float(neighbor_distances[0, 0]), 0.45)

    def test_displacement_takes_the_short_way_round(
        self,
    ):
        neighbor_search = search_neighbors.NeighborSearch(
            positions=_FACE_POSITIONS,
            periodicity=(True, False, False),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        _, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=1)
        displacements = neighbor_search.compute_displacements_to_neighbors(neighbor_indices=neighbor_indices)
        numpy.testing.assert_allclose(
            displacements[0, 0],
            [-0.1, 0.0, 0.0],
            atol=1e-12,
        )

    def test_displacements_for_a_subset_of_points_match_the_full_rows(
        self,
    ):
        random_generator = numpy.random.default_rng(seed=3)
        positions = random_generator.uniform(0.0, 1.0, size=(3, 60))
        neighbor_search = search_neighbors.NeighborSearch(
            positions=positions,
            periodicity=(True, False, True),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        _, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=5)
        all_displacements = neighbor_search.compute_displacements_to_neighbors(
            neighbor_indices=neighbor_indices,
        )
        point_indices = numpy.arange(20, 35)
        subset_displacements = neighbor_search.compute_displacements_to_neighbors(
            neighbor_indices=neighbor_indices[point_indices],
            point_indices=point_indices,
        )
        numpy.testing.assert_array_equal(
            subset_displacements,
            all_displacements[point_indices],
        )

    def test_query_finds_the_point_across_the_face(
        self,
    ):
        neighbor_search = search_neighbors.NeighborSearch(
            positions=_FACE_POSITIONS,
            periodicity=(True, False, False),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        _, nearest_indices = neighbor_search.query_nearest(
            query_positions=numpy.array([[0.99], [0.5], [0.5]]),
            num_neighbors=1,
        )
        self.assertEqual(int(nearest_indices[0, 0]), 2)
        _, nearest_indices = neighbor_search.query_nearest(
            query_positions=numpy.array([[0.01], [0.5], [0.5]]),
            num_neighbors=1,
        )
        self.assertEqual(int(nearest_indices[0, 0]), 0)


class TestNeighborSearch_ShiftedDomain(unittest.TestCase):

    def test_bounds_away_from_the_origin_match_a_brute_force_search(
        self,
    ):
        random_generator = numpy.random.default_rng(seed=0)
        axis_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-3.0,
            upper=5.0,
        )
        positions = random_generator.uniform(
            -3.0,
            5.0,
            size=(3, 300),
        )
        neighbor_search = search_neighbors.NeighborSearch(
            positions=positions,
            periodicity=(True, True, True),
            domain_bounds=(axis_bounds, axis_bounds, axis_bounds),
        )
        neighbor_distances, _ = neighbor_search.query_own_neighbors(num_neighbors=1)
        raw_displacements = positions[:, :, numpy.newaxis] - positions[:, numpy.newaxis, :]
        wrapped_displacements = raw_displacements - 8.0 * numpy.round(raw_displacements / 8.0)
        pair_distances = numpy.sqrt(
            numpy.sum(
                wrapped_displacements**2,
                axis=0,
            ),
        )
        numpy.fill_diagonal(pair_distances, numpy.inf)
        numpy.testing.assert_allclose(
            neighbor_distances[:, 0],
            numpy.min(pair_distances, axis=1),
        )


class TestNeighborSearch_Validation(unittest.TestCase):

    def test_rejects_positions_outside_the_domain(
        self,
    ):
        with self.assertRaises(ValueError):
            search_neighbors.NeighborSearch(
                positions=numpy.array([[1.5], [0.5], [0.5]]),
                periodicity=(False, False, False),
                domain_bounds=_UNIT_CUBE_BOUNDS,
            )

    def test_rejects_query_positions_outside_the_domain(
        self,
    ):
        neighbor_search = search_neighbors.NeighborSearch(
            positions=_FACE_POSITIONS,
            periodicity=(False, False, False),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        with self.assertRaises(ValueError):
            neighbor_search.query_nearest(
                query_positions=numpy.array([[-0.5], [0.5], [0.5]]),
                num_neighbors=1,
            )

    def test_rejects_more_neighbors_than_other_points(
        self,
    ):
        neighbor_search = search_neighbors.NeighborSearch(
            positions=_FACE_POSITIONS,
            periodicity=(False, False, False),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        with self.assertRaises(ValueError):
            neighbor_search.query_own_neighbors(num_neighbors=3)


class TestNeighborSearch_LocalSpacings(unittest.TestCase):

    def test_even_cloud_spacing_matches_volume_per_point(
        self,
    ):
        num_points = 20_000
        random_generator = numpy.random.default_rng(seed=0)
        neighbor_search = search_neighbors.NeighborSearch(
            positions=random_generator.uniform(
                low=0.0,
                high=1.0,
                size=(3, num_points),
            ),
            periodicity=(True, True, True),
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )
        local_spacings = neighbor_search.compute_local_spacings()
        expected_spacing = (1.0 / num_points)**(1.0 / 3.0)
        median_ratio = float(numpy.median(local_spacings)) / expected_spacing
        self.assertGreater(median_ratio, 0.95)
        self.assertLess(median_ratio, 1.05)


## } U-TEST
