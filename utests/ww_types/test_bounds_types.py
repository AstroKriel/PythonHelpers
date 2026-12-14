## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from jormi.ww_types import bounds_types

##
## === TEST SUITES
##


class TestBounds(unittest.TestCase):

    def test_holds_lower_and_upper(
        self,
    ) -> None:
        bounds = bounds_types.Bounds(
            lower=-1.0,
            upper=2.0,
        )
        self.assertEqual(bounds.lower, -1.0)
        self.assertEqual(bounds.upper, 2.0)

    def test_needs_no_order(
        self,
    ) -> None:
        bounds = bounds_types.Bounds(
            lower=2.0,
            upper=1.0,
        )
        self.assertGreater(bounds.lower, bounds.upper)

    def test_rejects_non_finite_values(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            bounds_types.Bounds(
                lower=float("-inf"),
                upper=1.0,
            )

    def test_rejects_non_numeric_values(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            bounds_types.Bounds(
                lower="0",  # pyright: ignore[reportArgumentType]
                upper=1.0,
            )


class TestIncreasingBounds(unittest.TestCase):

    def test_accepts_lower_below_upper(
        self,
    ) -> None:
        increasing_bounds = bounds_types.IncreasingBounds(
            lower=-1.0,
            upper=2.0,
        )
        self.assertIsInstance(
            increasing_bounds,
            bounds_types.Bounds,
        )

    def test_accepts_equal_lower_and_upper(
        self,
    ) -> None:
        increasing_bounds = bounds_types.IncreasingBounds(
            lower=1.0,
            upper=1.0,
        )
        self.assertEqual(
            increasing_bounds.lower,
            increasing_bounds.upper,
        )

    def test_rejects_lower_above_upper(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            bounds_types.IncreasingBounds(
                lower=2.0,
                upper=1.0,
            )

    def test_keeps_the_checks_of_bounds(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            bounds_types.IncreasingBounds(
                lower=float("-inf"),
                upper=1.0,
            )


class TestStrictlyIncreasingBounds(unittest.TestCase):

    def test_accepts_lower_below_upper(
        self,
    ) -> None:
        strictly_increasing_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-1.0,
            upper=2.0,
        )
        self.assertIsInstance(
            strictly_increasing_bounds,
            bounds_types.IncreasingBounds,
        )

    def test_rejects_equal_lower_and_upper(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            bounds_types.StrictlyIncreasingBounds(
                lower=1.0,
                upper=1.0,
            )

    def test_rejects_lower_above_upper(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            bounds_types.StrictlyIncreasingBounds(
                lower=2.0,
                upper=1.0,
            )

    def test_keeps_the_checks_of_bounds(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            bounds_types.StrictlyIncreasingBounds(
                lower=float("-inf"),
                upper=1.0,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
