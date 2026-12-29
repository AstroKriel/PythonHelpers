## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays import guard_nonfinite_values

##
## === TEST SUITES
##


class TestCheckArrayHasZeroValues(unittest.TestCase):

    def test_clean_array_returns_false(
        self,
    ) -> None:
        result = guard_nonfinite_values.check_array_has_zero_values(
            numpy.array([1.0, 2.0, 3.0]),
        )
        self.assertFalse(result)

    def test_array_with_zeros_raises(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            guard_nonfinite_values.check_array_has_zero_values(
                numpy.array([1.0, 0.0, 3.0]),
            )

    def test_raise_error_false_returns_true(
        self,
    ) -> None:
        result = guard_nonfinite_values.check_array_has_zero_values(
            numpy.array([1.0, 0.0, 3.0]),
            raise_error=False,
        )
        self.assertTrue(result)

    def test_raise_error_false_does_not_raise(
        self,
    ) -> None:
        guard_nonfinite_values.check_array_has_zero_values(
            numpy.array([0.0]),
            raise_error=False,
        )


class TestCheckArrayHasNonfiniteValues(unittest.TestCase):

    def test_clean_array_returns_false(
        self,
    ) -> None:
        result = guard_nonfinite_values.check_array_has_nonfinite_values(
            numpy.array([1.0, 2.0, 3.0]),
        )
        self.assertFalse(result)

    def test_nan_raises(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            guard_nonfinite_values.check_array_has_nonfinite_values(
                numpy.array([1.0, numpy.nan, 3.0]),
            )

    def test_posinf_raises(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            guard_nonfinite_values.check_array_has_nonfinite_values(
                numpy.array([1.0, numpy.inf, 3.0]),
            )

    def test_neginf_raises(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            guard_nonfinite_values.check_array_has_nonfinite_values(
                numpy.array([1.0, -numpy.inf, 3.0]),
            )

    def test_check_nan_false_ignores_nan(
        self,
    ) -> None:
        result = guard_nonfinite_values.check_array_has_nonfinite_values(
            numpy.array([numpy.nan]),
            check_nan=False,
        )
        self.assertFalse(result)

    def test_check_posinf_false_ignores_posinf(
        self,
    ) -> None:
        result = guard_nonfinite_values.check_array_has_nonfinite_values(
            numpy.array([numpy.inf]),
            check_posinf=False,
        )
        self.assertFalse(result)

    def test_check_neginf_false_ignores_neginf(
        self,
    ) -> None:
        result = guard_nonfinite_values.check_array_has_nonfinite_values(
            numpy.array([-numpy.inf]),
            check_neginf=False,
        )
        self.assertFalse(result)

    def test_raise_error_false_returns_true(
        self,
    ) -> None:
        result = guard_nonfinite_values.check_array_has_nonfinite_values(
            numpy.array([numpy.nan]),
            raise_error=False,
        )
        self.assertTrue(result)


class TestZeroNonfiniteValuesInplace(unittest.TestCase):

    def test_nan_replaced_with_zero(
        self,
    ) -> None:
        array = numpy.array([1.0, numpy.nan, 3.0])
        guard_nonfinite_values.zero_nonfinite_values_inplace(array)
        self.assertEqual(
            array[1],
            0.0,
        )

    def test_posinf_replaced_with_zero(
        self,
    ) -> None:
        array = numpy.array([1.0, numpy.inf, 3.0])
        guard_nonfinite_values.zero_nonfinite_values_inplace(array)
        self.assertEqual(
            array[1],
            0.0,
        )

    def test_neginf_replaced_with_zero(
        self,
    ) -> None:
        array = numpy.array([1.0, -numpy.inf, 3.0])
        guard_nonfinite_values.zero_nonfinite_values_inplace(array)
        self.assertEqual(
            array[1],
            0.0,
        )

    def test_clean_array_unchanged(
        self,
    ) -> None:
        array = numpy.array([1.0, 2.0, 3.0])
        original = array.copy()
        guard_nonfinite_values.zero_nonfinite_values_inplace(array)
        numpy.testing.assert_array_equal(
            array,
            original,
        )

    def test_zero_nan_false_leaves_nan(
        self,
    ) -> None:
        array = numpy.array([numpy.nan])
        guard_nonfinite_values.zero_nonfinite_values_inplace(
            array,
            zero_nan=False,
        )
        self.assertTrue(
            numpy.isnan(array[0]),
        )

    def test_zero_posinf_false_leaves_posinf(
        self,
    ) -> None:
        array = numpy.array([numpy.inf])
        guard_nonfinite_values.zero_nonfinite_values_inplace(
            array,
            zero_posinf=False,
        )
        self.assertTrue(
            numpy.isposinf(array[0]),
        )

    def test_zero_neginf_false_leaves_neginf(
        self,
    ) -> None:
        array = numpy.array([-numpy.inf])
        guard_nonfinite_values.zero_nonfinite_values_inplace(
            array,
            zero_neginf=False,
        )
        self.assertTrue(
            numpy.isneginf(array[0]),
        )

    def test_list_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            guard_nonfinite_values.zero_nonfinite_values_inplace(
                [numpy.nan],  # pyright: ignore[reportArgumentType]
            )


class TestSuppressDivideAndInvalidWarnings(unittest.TestCase):

    def test_usable_as_context_manager(
        self,
    ) -> None:
        with guard_nonfinite_values.suppress_divide_and_invalid_warnings():
            result = numpy.array([1.0]) / numpy.array([0.0])
        self.assertTrue(
            numpy.isposinf(result[0]),
        )

    def test_returns_context_manager(
        self,
    ) -> None:
        ctx = guard_nonfinite_values.suppress_divide_and_invalid_warnings()
        self.assertTrue(
            hasattr(
                ctx,
                "__enter__",
            ),
        )
        self.assertTrue(
            hasattr(
                ctx,
                "__exit__",
            ),
        )


class TestComputeSafeLog10(unittest.TestCase):

    def test_positive_values(
        self,
    ) -> None:
        result = guard_nonfinite_values.compute_safe_log10(
            numpy.array([1.0, 10.0, 100.0]),
        )
        numpy.testing.assert_array_almost_equal(
            result,
            [0.0, 1.0, 2.0],
        )

    def test_zero_gives_nan(
        self,
    ) -> None:
        result = guard_nonfinite_values.compute_safe_log10(
            numpy.array([0.0]),
        )
        self.assertTrue(
            numpy.isnan(
                result[0],
            ),
        )

    def test_negative_gives_nan(
        self,
    ) -> None:
        result = guard_nonfinite_values.compute_safe_log10(
            numpy.array([-1.0, -100.0]),
        )
        self.assertTrue(
            numpy.all(
                numpy.isnan(
                    result,
                ),
            ),
        )

    def test_mixed_array(
        self,
    ) -> None:
        result = guard_nonfinite_values.compute_safe_log10(
            numpy.array([-1.0, 0.0, 10.0]),
        )
        self.assertTrue(
            numpy.isnan(
                result[0],
            ),
        )
        self.assertTrue(
            numpy.isnan(
                result[1],
            ),
        )
        self.assertAlmostEqual(
            result[2],
            1.0,
        )

    def test_integer_array_returns_float(
        self,
    ) -> None:
        result = guard_nonfinite_values.compute_safe_log10(
            numpy.array([1, 10, 100]),
        )
        self.assertEqual(
            result.dtype,
            numpy.float64,
        )

    def test_output_shape_matches_input(
        self,
    ) -> None:
        array = numpy.ones((3, 4))
        result = guard_nonfinite_values.compute_safe_log10(array)
        self.assertEqual(
            result.shape,
            array.shape,
        )

    def test_list_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            guard_nonfinite_values.compute_safe_log10(
                [10.0],  # pyright: ignore[reportArgumentType]
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
