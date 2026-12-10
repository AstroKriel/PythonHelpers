## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays import allocate_farrays

_N = 4
_SSHAPE = (_N, _N, _N)

##
## === TEST SUITES
##


class TestEnsureFarrayMetadata(unittest.TestCase):

    def test_allocates_when_farray_is_none(
        self,
    ) -> None:
        out = allocate_farrays.ensure_farray_metadata(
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
        out = allocate_farrays.ensure_farray_metadata(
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
        out = allocate_farrays.ensure_farray_metadata(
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
        out = allocate_farrays.ensure_farray_metadata(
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
        out = allocate_farrays.ensure_farray_metadata(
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
        out = allocate_farrays.ensure_farray_metadata(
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


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
