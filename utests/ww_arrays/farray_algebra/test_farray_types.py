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
_SSHAPE = (_N, _N, _N)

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
        farray_types.ensure_varray(numpy.zeros((3, 10)))

    def test_rejects_wrong_leading_axis(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_varray(numpy.zeros((10, 3)))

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
        farray_types.ensure_r2tarray(numpy.zeros((3, 3, 10)))

    def test_rejects_wrong_second_axis(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_r2tarray(numpy.zeros((3, 2, 10)))

    def test_rejects_bare_matrix(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_r2tarray(numpy.zeros((3, 3)))


class TestEnsureUvarrayMagnitude(unittest.TestCase):

    def test_accepts_unit_vectors(
        self,
    ) -> None:
        uvarray = numpy.zeros((3, 10))
        uvarray[2] = 1.0
        farray_types.ensure_uvarray_magnitude(uvarray)

    def test_rejects_non_unit_vectors(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_types.ensure_uvarray_magnitude(numpy.full((3, 10), 1.0))

    def test_rejects_nonfinite_vectors(
        self,
    ) -> None:
        uvarray = numpy.zeros((3, 10))
        uvarray[0] = 1.0
        uvarray[0, 3] = numpy.nan
        with self.assertRaises(ValueError):
            farray_types.ensure_uvarray_magnitude(uvarray)


class TestEnsureFarrayMetadata(unittest.TestCase):

    def test_allocates_when_farray_is_none(
        self,
    ) -> None:
        out = farray_types.ensure_farray_metadata(
            farray_shape=_SSHAPE,
            farray=None,
        )
        self.assertEqual(
            out.shape,
            _SSHAPE,
        )

    def test_default_dtype_is_float64(
        self,
    ) -> None:
        out = farray_types.ensure_farray_metadata(
            farray_shape=_SSHAPE,
            farray=None,
        )
        self.assertEqual(
            out.dtype,
            numpy.float64,
        )

    def test_respects_explicit_dtype(
        self,
    ) -> None:
        out = farray_types.ensure_farray_metadata(
            farray_shape=_SSHAPE,
            farray=None,
            dtype=numpy.float32,
        )
        self.assertEqual(
            out.dtype,
            numpy.float32,
        )

    def test_reuses_compatible_farray(
        self,
    ) -> None:
        existing = numpy.zeros(_SSHAPE, dtype=numpy.float64)
        out = farray_types.ensure_farray_metadata(
            farray_shape=_SSHAPE,
            farray=existing,
        )
        self.assertIs(
            out,
            existing,
        )

    def test_reallocates_on_shape_mismatch(
        self,
    ) -> None:
        existing = numpy.zeros((_N, _N), dtype=numpy.float64)
        out = farray_types.ensure_farray_metadata(
            farray_shape=_SSHAPE,
            farray=existing,
        )
        self.assertEqual(
            out.shape,
            _SSHAPE,
        )
        self.assertIsNot(
            out,
            existing,
        )

    def test_reallocates_on_dtype_mismatch(
        self,
    ) -> None:
        existing = numpy.zeros(_SSHAPE, dtype=numpy.float32)
        out = farray_types.ensure_farray_metadata(
            farray_shape=_SSHAPE,
            farray=existing,
            dtype=numpy.float64,
        )
        self.assertIsNot(
            out,
            existing,
        )
        self.assertEqual(
            out.dtype,
            numpy.float64,
        )


## } U-TEST
