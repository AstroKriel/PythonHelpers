## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_validation import validate_arrays

##
## === TEST SUITES
##


class TestEnsureNonnegativeArray(unittest.TestCase):

    def test_accepts_zeros_and_positives(
        self,
    ) -> None:
        validate_arrays.ensure_nonnegative_array(
            array=numpy.array([0.0, 1.0, 2.0]),
        )

    def test_rejects_a_negative_value(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_arrays.ensure_nonnegative_array(
                array=numpy.array([0.0, -1e-12, 2.0]),
            )


class TestEnsureStrictlyIncreasingArray(unittest.TestCase):

    def test_accepts_an_increasing_array(
        self,
    ) -> None:
        validate_arrays.ensure_strictly_increasing_array(
            array=numpy.array([0.0, 1e-12, 2.0]),
        )

    def test_rejects_a_repeated_value(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_arrays.ensure_strictly_increasing_array(
                array=numpy.array([0.0, 1.0, 1.0]),
            )

    def test_rejects_a_decrease(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_arrays.ensure_strictly_increasing_array(
                array=numpy.array([0.0, 2.0, 1.0]),
            )

    def test_rejects_a_non_1d_array(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_arrays.ensure_strictly_increasing_array(
                array=numpy.ones((2, 2)),
            )


## } U-TEST
