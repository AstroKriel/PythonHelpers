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
from jormi.ww_arrays.point_cloud.farrays_3d import resample_onto_uniform_grid

##
## === HELPERS
##

_DOMAIN_BOUNDS = (
    bounds_types.StrictlyIncreasingBounds(
        lower=-1.0,
        upper=1.0,
    ),
    bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    ),
    bounds_types.StrictlyIncreasingBounds(
        lower=2.0,
        upper=5.0,
    ),
)
_CELL_CENTERS_3D = (
    numpy.linspace(-0.9, 0.9, 7),
    numpy.linspace(0.1, 0.9, 5),
    numpy.linspace(2.1, 4.9, 6),
)


def _make_neighbor_search(
    *,
    num_points: int,
    periodicity: tuple[bool, bool, bool],
) -> search_neighbors.NeighborSearch:
    random_generator = numpy.random.default_rng(seed=0)
    positions = numpy.stack(
        [
            random_generator.uniform(
                low=_axis_bounds.lower,
                high=_axis_bounds.upper,
                size=num_points,
            ) for _axis_bounds in _DOMAIN_BOUNDS
        ],
    )
    return search_neighbors.NeighborSearch(
        positions=positions,
        periodicity=periodicity,
        domain_bounds=_DOMAIN_BOUNDS,
    )


##
## === TEST SUITES
##


class TestResampleSarray_NearestCell(unittest.TestCase):

    def test_every_grid_cell_matches_a_direct_search_over_all_points(
        self,
    ):
        for periodicity in [(False, False, False), (True, False, True), (True, True, True)]:
            with self.subTest(periodicity=periodicity):
                neighbor_search = _make_neighbor_search(
                    num_points=50,
                    periodicity=periodicity,
                )
                ## each point holds its own index, so the result names the point that was picked
                sarray_3d = resample_onto_uniform_grid.resample_sarray_by_nearest_cell(
                    numpy.arange(50),
                    neighbor_search=neighbor_search,
                    cell_centers_3d=_CELL_CENTERS_3D,
                )
                grid_positions = numpy.stack(
                    numpy.meshgrid(
                        *_CELL_CENTERS_3D,
                        indexing="ij",
                    ),
                )
                displacements = grid_positions[..., numpy.newaxis] - neighbor_search.positions[
                    :,
                    None,
                    None,
                    None,
                    :,
                ]
                for axis_index, axis_bounds in enumerate(_DOMAIN_BOUNDS):
                    if periodicity[axis_index]:
                        axis_period = axis_bounds.upper - axis_bounds.lower
                        num_axis_periods = numpy.round(displacements[axis_index] / axis_period)
                        displacements[axis_index] -= axis_period * num_axis_periods
                squared_distances = numpy.sum(displacements**2, axis=0)
                expected_sarray_3d = numpy.argmin(squared_distances, axis=-1)
                numpy.testing.assert_array_equal(sarray_3d, expected_sarray_3d)

    def test_result_keeps_the_dtype(
        self,
    ):
        sarray_3d = resample_onto_uniform_grid.resample_sarray_by_nearest_cell(
            numpy.ones(50, dtype=numpy.float32),
            neighbor_search=_make_neighbor_search(
                num_points=50,
                periodicity=(False, False, False),
            ),
            cell_centers_3d=_CELL_CENTERS_3D,
        )
        self.assertEqual(sarray_3d.shape, (7, 5, 6))
        self.assertEqual(sarray_3d.dtype, numpy.float32)


class TestResampleSarray_Validation(unittest.TestCase):

    def test_rejects_an_array_of_another_length(
        self,
    ):
        with self.assertRaises(ValueError):
            resample_onto_uniform_grid.resample_sarray_by_nearest_cell(
                numpy.ones(49),
                neighbor_search=_make_neighbor_search(
                    num_points=50,
                    periodicity=(False, False, False),
                ),
                cell_centers_3d=_CELL_CENTERS_3D,
            )

    def test_rejects_cell_centres_outside_the_domain(
        self,
    ):
        x0_centers, x1_centers, x2_centers = _CELL_CENTERS_3D
        with self.assertRaises(ValueError):
            resample_onto_uniform_grid.resample_sarray_by_nearest_cell(
                numpy.ones(50),
                neighbor_search=_make_neighbor_search(
                    num_points=50,
                    periodicity=(False, False, False),
                ),
                cell_centers_3d=(x0_centers, x1_centers + 0.5, x2_centers),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
