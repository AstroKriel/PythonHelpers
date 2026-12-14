## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from jormi.ww_validation import validate_tolerances

##
## === TEST SUITES
##


class TestTolerance(unittest.TestCase):

    def test_defaults_to_zero(
        self,
    ) -> None:
        tolerance = validate_tolerances.Tolerance()
        self.assertEqual(tolerance.get_allowed_difference(reference_value=10.0), 0.0)

    def test_allowed_difference_adds_absolute_and_relative(
        self,
    ) -> None:
        tolerance = validate_tolerances.Tolerance(
            absolute=0.5,
            relative=0.1,
        )
        self.assertAlmostEqual(tolerance.get_allowed_difference(reference_value=-10.0), 1.5)

    def test_rejects_negative_values(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_tolerances.Tolerance(relative=-1e-12)

    def test_rejects_non_finite_values(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_tolerances.Tolerance(absolute=float("inf"))


class TestEnsureCloseTo(unittest.TestCase):

    def test_accepts_value_within_tolerance(
        self,
    ) -> None:
        validate_tolerances.ensure_close_to(
            param=1.0 + 1e-9,
            target_value=1.0,
        )

    def test_rejects_value_outside_tolerance(
        self,
    ) -> None:
        with self.assertRaises(ValueError) as assert_context:
            validate_tolerances.ensure_close_to(
                param=1.1,
                target_value=1.0,
                param_name="total_probability",
            )
        self.assertIn(
            "total_probability",
            str(assert_context.exception),
        )

    def test_rejects_non_finite_target_value(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            validate_tolerances.ensure_close_to(
                param=1.0,
                target_value=float("nan"),
            )

    def test_relative_tolerance_scales_with_target(
        self,
    ) -> None:
        ## the same absolute offset of 0.5 is within 1e-6 of 1e6 but not of 1
        validate_tolerances.ensure_close_to(
            param=1e6 + 0.5,
            target_value=1e6,
        )
        with self.assertRaises(ValueError):
            validate_tolerances.ensure_close_to(
                param=1.5,
                target_value=1.0,
            )

    def test_zero_target_relies_on_absolute_tolerance(
        self,
    ) -> None:
        validate_tolerances.ensure_close_to(
            param=1e-13,
            target_value=0.0,
        )
        with self.assertRaises(ValueError):
            validate_tolerances.ensure_close_to(
                param=1e-9,
                target_value=0.0,
            )

    def test_uses_the_given_tolerance(
        self,
    ) -> None:
        validate_tolerances.ensure_close_to(
            param=1.5,
            target_value=1.0,
            tolerance=validate_tolerances.Tolerance(absolute=0.5),
        )
        with self.assertRaises(ValueError):
            validate_tolerances.ensure_close_to(
                param=1.0 + 1e-9,
                target_value=1.0,
                tolerance=validate_tolerances.Tolerance(),
            )

    def test_rejects_non_finite_param(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            validate_tolerances.ensure_close_to(
                param=float("nan"),
                target_value=1.0,
            )

    def test_rejects_a_tolerance_of_the_wrong_type(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            validate_tolerances.ensure_close_to(
                param=1.0,
                target_value=1.0,
                tolerance=1e-6,  # pyright: ignore[reportArgumentType]
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
