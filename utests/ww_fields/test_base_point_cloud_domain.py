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
from jormi.ww_fields import _domain_models

##
## === CONSTANTS
##

_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)

##
## === HELPERS
##


def _make_point_cloud_domain(
    *,
    num_cells: int,
    with_volumes: bool,
) -> _domain_models.PointCloudDomain:
    random_generator = numpy.random.default_rng(seed=0)
    positions = random_generator.uniform(
        0.0,
        1.0,
        size=(3, num_cells),
    )
    volumes = None
    if with_volumes:
        volumes = numpy.full(num_cells, 1.0 / num_cells)
    return _domain_models.PointCloudDomain(
        num_sdims=3,
        periodicity=(False, False, False),
        domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
        positions=positions,
        volumes=volumes,
    )


##
## === TEST SUITES
##


class TestConstruction(unittest.TestCase):

    def test_num_cells_counts_the_trailing_axis(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(
            num_cells=50,
            with_volumes=False,
        )
        self.assertEqual(
            point_cloud_domain.num_cells,
            50,
        )
        self.assertEqual(
            point_cloud_domain.expected_sdims_shape,
            (50, ),
        )

    def test_total_cell_volume_sums_volumes(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(
            num_cells=50,
            with_volumes=True,
        )
        self.assertAlmostEqual(
            point_cloud_domain.total_cell_volume,
            1.0,
        )

    def test_neighbor_search_indexes_cells(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(
            num_cells=50,
            with_volumes=False,
        )
        _distances, nearest_indices = point_cloud_domain.neighbor_search.query_nearest(
            query_positions=point_cloud_domain.positions[:, 7:8],
            num_neighbors=1,
        )
        self.assertEqual(
            int(nearest_indices[0, 0]),
            7,
        )


class TestValidation(unittest.TestCase):

    def test_rejects_positions_with_cells_first(
        self,
    ):
        random_generator = numpy.random.default_rng(seed=1)
        with self.assertRaises(ValueError):
            _domain_models.PointCloudDomain(
                num_sdims=3,
                periodicity=(False, False, False),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
                positions=random_generator.uniform(0.0, 1.0, size=(50, 3)),
            )

    def test_rejects_volumes_of_wrong_length(
        self,
    ):
        random_generator = numpy.random.default_rng(seed=2)
        with self.assertRaises(ValueError):
            _domain_models.PointCloudDomain(
                num_sdims=3,
                periodicity=(False, False, False),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
                positions=random_generator.uniform(0.0, 1.0, size=(3, 50)),
                volumes=numpy.ones(49),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
