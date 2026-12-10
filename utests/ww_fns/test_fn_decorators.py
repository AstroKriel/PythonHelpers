## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from jormi.ww_fns import fn_decorators

##
## === TEST SUITE
##


class TestTimeFn_Errors(unittest.TestCase):

    def test_original_exception_type_propagates(
        self,
    ):

        @fn_decorators.time_fn
        def raise_key_error() -> None:
            raise KeyError("missing")

        with self.assertRaises(KeyError):
            raise_key_error()

    def test_result_is_returned(
        self,
    ):

        @fn_decorators.time_fn
        def return_value() -> int:
            return 7

        self.assertEqual(
            return_value(),
            7,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
