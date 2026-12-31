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
from jormi.ww_arrays.farray_algebra import tensor_operators

_NUM_POINTS = 50

##
## === HELPERS
##


def _random_point_cloud_r2tarray(
    *,
    seed: int,
) -> NDArray[Any]:
    random_generator = numpy.random.default_rng(seed)
    r2tarray = random_generator.standard_normal((3, 3, _NUM_POINTS))
    return r2tarray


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


class TestTensorParts(unittest.TestCase):

    def test_trace_matches_diagonal_sum(
        self,
    ) -> None:
        r2tarray = _random_point_cloud_r2tarray(seed=1)
        numpy.testing.assert_allclose(
            tensor_operators.compute_r2tarray_trace(r2tarray),
            r2tarray[0, 0] + r2tarray[1, 1] + r2tarray[2, 2],
            rtol=1e-14,
        )

    def test_symmetric_and_antisymmetric_parts_sum_to_tensor(
        self,
    ) -> None:
        r2tarray = _random_point_cloud_r2tarray(seed=2)
        symmetric_r2tarray = tensor_operators.compute_r2tarray_symmetric_part(r2tarray)
        antisymmetric_r2tarray = tensor_operators.compute_r2tarray_antisymmetric_part(r2tarray)
        numpy.testing.assert_allclose(
            symmetric_r2tarray,
            numpy.swapaxes(symmetric_r2tarray, 0, 1),
            rtol=0,
        )
        numpy.testing.assert_allclose(
            antisymmetric_r2tarray,
            -numpy.swapaxes(antisymmetric_r2tarray, 0, 1),
            rtol=0,
        )
        numpy.testing.assert_allclose(
            symmetric_r2tarray + antisymmetric_r2tarray,
            r2tarray,
            rtol=1e-14,
            atol=1e-15,
        )

    def test_traceless_symmetric_part_is_symmetric_and_traceless(
        self,
    ) -> None:
        r2tarray = _random_point_cloud_r2tarray(seed=3)
        traceless_r2tarray = tensor_operators.compute_r2tarray_traceless_symmetric_part(r2tarray)
        numpy.testing.assert_allclose(
            traceless_r2tarray,
            numpy.swapaxes(traceless_r2tarray, 0, 1),
            rtol=0,
        )
        numpy.testing.assert_allclose(
            tensor_operators.compute_r2tarray_trace(traceless_r2tarray),
            0.0,
            atol=1e-14,
        )

    def test_magnitude_matches_frobenius_norm(
        self,
    ) -> None:
        r2tarray = _random_point_cloud_r2tarray(seed=4)
        numpy.testing.assert_allclose(
            tensor_operators.compute_r2tarray_magnitude(r2tarray),
            numpy.sqrt(
                numpy.sum(
                    r2tarray**2,
                    axis=(0, 1),
                ),
            ),
            rtol=1e-14,
        )


class TestTensorContractions(unittest.TestCase):

    def test_contraction_acts_on_second_index(
        self,
    ) -> None:
        r2tarray = _random_point_cloud_r2tarray(seed=5)
        varray = _random_point_cloud_varray(seed=6)
        expected_varray = numpy.stack([numpy.sum(r2tarray[_comp_j] * varray, axis=0) for _comp_j in range(3)])
        numpy.testing.assert_allclose(
            tensor_operators.compute_r2tarray_varray_contraction(
                r2tarray=r2tarray,
                varray=varray,
            ),
            expected_varray,
            rtol=1e-12,
        )

    def test_double_dot_matches_quadratic_form(
        self,
    ) -> None:
        r2tarray = _random_point_cloud_r2tarray(seed=7)
        varray = _random_point_cloud_varray(seed=8)
        expected_sarray = numpy.array(
            [
                varray[:, _point_index] @ r2tarray[:, :, _point_index] @ varray[:, _point_index]
                for _point_index in range(_NUM_POINTS)
            ],
        )
        numpy.testing.assert_allclose(
            tensor_operators.compute_varray_r2tarray_double_dot(
                varray=varray,
                r2tarray=r2tarray,
            ),
            expected_sarray,
            rtol=1e-12,
        )

    def test_rejects_mismatched_locations(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            tensor_operators.compute_r2tarray_varray_contraction(
                r2tarray=numpy.zeros((3, 3, _NUM_POINTS)),
                varray=numpy.zeros((3, _NUM_POINTS + 1)),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
