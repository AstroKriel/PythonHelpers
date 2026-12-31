## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays.farray_algebra import farray_types

_N = 4
_NUM_POINTS = 10

##
## === TEST SUITES
##


class TestEnsureVarray(unittest.TestCase):

    def test_accepts_grid_layout(
        self,
    ) -> None:
        farray_types.ensure_varray(numpy.zeros((3, _N, _N, _N)))

    def test_accepts_point_cloud_layout(
        self,
    ) -> None:
        farray_types.ensure_varray(numpy.zeros((3, _NUM_POINTS)))

    def test_rejects_wrong_leading_axis(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_varray(numpy.zeros((_NUM_POINTS, 3)))

    def test_rejects_bare_vector(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_varray(numpy.zeros(3))


class TestEnsureR2tarray(unittest.TestCase):

    def test_accepts_grid_layout(
        self,
    ) -> None:
        farray_types.ensure_r2tarray(numpy.zeros((3, 3, _N, _N, _N)))

    def test_accepts_point_cloud_layout(
        self,
    ) -> None:
        farray_types.ensure_r2tarray(numpy.zeros((3, 3, _NUM_POINTS)))

    def test_rejects_wrong_second_axis(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_r2tarray(numpy.zeros((3, 2, _NUM_POINTS)))

    def test_rejects_bare_matrix(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_r2tarray(numpy.zeros((3, 3)))


class TestEnsureUnitMagnitudeVarray(unittest.TestCase):

    def test_accepts_unit_vectors(
        self,
    ) -> None:
        uvarray = numpy.zeros((3, _NUM_POINTS))
        uvarray[2] = 1.0
        farray_types.ensure_unit_magnitude_varray(uvarray)

    def test_rejects_non_unit_vectors(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_unit_magnitude_varray(
                numpy.full(
                    (3, _NUM_POINTS),
                    1.0,
                ),
            )

    def test_rejects_nonfinite_vectors(
        self,
    ) -> None:
        uvarray = numpy.zeros((3, _NUM_POINTS))
        uvarray[0] = 1.0
        uvarray[0, 3] = numpy.nan
        with self.assertRaises(ValueError):
            farray_types.ensure_unit_magnitude_varray(uvarray)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
