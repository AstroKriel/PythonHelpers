## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

from numpy.typing import NDArray

## personal
from heimdall import bounds_types

## local
from jormi.ww_fields import _domain_models
from jormi.ww_fields.point_cloud.fields_3d import domain_models

##
## === HELPERS
##

_NUM_CELLS = 50
_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
_DOMAIN_BOUNDS = (_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS)


def _generate_positions(
    *,
    num_sdims: int,
) -> NDArray[numpy.float64]:
    random_generator = numpy.random.default_rng(seed=0)
    return random_generator.uniform(
        0.0,
        1.0,
        size=(num_sdims, _NUM_CELLS),
    )


##
## === TEST SUITES
##


class TestPointCloudDomain3D(unittest.TestCase):

    def test_num_sdims_is_three(
        self,
    ):
        point_cloud_domain_3d = domain_models.PointCloudDomain_3D(
            periodicity=(True, True, True),
            domain_bounds=_DOMAIN_BOUNDS,
            positions=_generate_positions(num_sdims=3),
        )
        self.assertEqual(
            point_cloud_domain_3d.num_sdims,
            3,
        )
        self.assertEqual(
            point_cloud_domain_3d.num_cells,
            _NUM_CELLS,
        )

    def test_num_sdims_cannot_be_set(
        self,
    ):
        with self.assertRaises(TypeError):
            domain_models.PointCloudDomain_3D(
                num_sdims=2,  # pyright: ignore[reportCallIssue]
                periodicity=(True, True, True),
                domain_bounds=_DOMAIN_BOUNDS,
                positions=_generate_positions(num_sdims=3),
            )

    def test_two_dimensional_positions_raise(
        self,
    ):
        with self.assertRaises(ValueError):
            domain_models.PointCloudDomain_3D(
                periodicity=(True, True, True),
                domain_bounds=_DOMAIN_BOUNDS,
                positions=_generate_positions(num_sdims=2),
            )

    def test_two_axis_periodicity_raises(
        self,
    ):
        with self.assertRaises(ValueError):
            domain_models.PointCloudDomain_3D(
                periodicity=(True, True),  # pyright: ignore[reportArgumentType]
                domain_bounds=_DOMAIN_BOUNDS,
                positions=_generate_positions(num_sdims=3),
            )

    def test_position_outside_the_bounds_raises(
        self,
    ):
        positions = _generate_positions(num_sdims=3)
        positions[1, 0] = 1.5
        with self.assertRaises(ValueError):
            domain_models.PointCloudDomain_3D(
                periodicity=(False, False, False),
                domain_bounds=_DOMAIN_BOUNDS,
                positions=positions,
            )

    def test_position_on_the_upper_bound_needs_an_open_axis(
        self,
    ):
        positions = _generate_positions(num_sdims=3)
        positions[0, 0] = 1.0
        domain_models.PointCloudDomain_3D(
            periodicity=(False, True, True),
            domain_bounds=_DOMAIN_BOUNDS,
            positions=positions,
        )
        with self.assertRaises(ValueError):
            domain_models.PointCloudDomain_3D(
                periodicity=(True, True, True),
                domain_bounds=_DOMAIN_BOUNDS,
                positions=positions,
            )


class TestEnsure3DPointCloudDomain(unittest.TestCase):

    def test_3d_domain_passes(
        self,
    ):
        domain_models.ensure_3d_point_cloud_domain(
            domain_models.PointCloudDomain_3D(
                periodicity=(False, False, False),
                domain_bounds=_DOMAIN_BOUNDS,
                positions=_generate_positions(num_sdims=3),
            ),
        )

    def test_base_domain_raises(
        self,
    ):
        point_cloud_domain = _domain_models.PointCloudDomain(
            num_sdims=3,
            periodicity=(False, False, False),
            domain_bounds=_DOMAIN_BOUNDS,
            positions=_generate_positions(num_sdims=3),
        )
        with self.assertRaises(TypeError):
            domain_models.ensure_3d_point_cloud_domain(
                point_cloud_domain,  # pyright: ignore[reportArgumentType]
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
