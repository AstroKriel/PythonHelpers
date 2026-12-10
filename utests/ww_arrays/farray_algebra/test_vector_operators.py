## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_arrays.farray_algebra import vector_operators

_NUM_POINTS = 50

##
## === HELPERS
##


def _random_point_cloud_varray(
    *,
    seed: int,
) -> NDArray[Any]:
    random_generator = numpy.random.default_rng(seed)
    varray = random_generator.standard_normal((3, _NUM_POINTS))
    return varray


##
## === TEST SUITES
##


class TestPointCloudLayout(unittest.TestCase):

    def test_sum_of_squares_matches_numpy(
        self,
    ) -> None:
        varray = _random_point_cloud_varray(seed=1)
        numpy.testing.assert_allclose(
            vector_operators.compute_sum_of_varray_comps_squared(varray),
            numpy.sum(varray**2, axis=0),
            rtol=1e-14,
        )

    def test_dot_matches_numpy(
        self,
    ) -> None:
        f_varray = _random_point_cloud_varray(seed=1)
        g_varray = _random_point_cloud_varray(seed=2)
        numpy.testing.assert_allclose(
            vector_operators.compute_dot_over_varray_comps(
                f_varray=f_varray,
                g_varray=g_varray,
            ),
            numpy.sum(f_varray * g_varray, axis=0),
            rtol=1e-12,
        )

    def test_cross_matches_numpy(
        self,
    ) -> None:
        f_varray = _random_point_cloud_varray(seed=1)
        g_varray = _random_point_cloud_varray(seed=2)
        numpy.testing.assert_allclose(
            vector_operators.compute_varray_cross_product(
                f_varray=f_varray,
                g_varray=g_varray,
            ),
            numpy.cross(f_varray, g_varray, axis=0),
            rtol=1e-12,
        )

    def test_magnitude_matches_numpy(
        self,
    ) -> None:
        varray = _random_point_cloud_varray(seed=3)
        numpy.testing.assert_allclose(
            vector_operators.compute_varray_magnitude(varray),
            numpy.linalg.norm(varray, axis=0),
            rtol=1e-14,
        )

    def test_normalized_has_unit_magnitude_and_zeroes_null_vectors(
        self,
    ) -> None:
        varray = _random_point_cloud_varray(seed=4)
        varray[:, 0] = 0.0
        uvarray = vector_operators.compute_varray_normalized(varray)
        magnitudes = numpy.linalg.norm(uvarray, axis=0)
        numpy.testing.assert_allclose(magnitudes[1:], 1.0, rtol=1e-14)
        self.assertTrue(numpy.all(uvarray[:, 0] == 0.0))

    def test_rejects_cells_first_layout(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            vector_operators.compute_varray_magnitude(numpy.zeros((_NUM_POINTS, 3)))

    def test_rejects_mismatched_shapes(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            vector_operators.compute_dot_over_varray_comps(
                f_varray=numpy.zeros((3, _NUM_POINTS)),
                g_varray=numpy.zeros((3, _NUM_POINTS + 1)),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
