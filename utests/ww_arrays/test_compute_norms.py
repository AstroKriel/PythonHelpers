## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays import compute_norms

##
## === TEST SUITES
##


class TestComputeRms(unittest.TestCase):

    def test_uniform_array(
        self,
    ) -> None:
        self.assertAlmostEqual(
            compute_norms.compute_rms(
                numpy.full(
                    4,
                    3.0,
                ),
            ),
            3.0,
        )

    def test_zero_array(
        self,
    ) -> None:
        self.assertAlmostEqual(
            compute_norms.compute_rms(numpy.zeros(4)),
            0.0,
        )

    def test_known_case(
        self,
    ) -> None:
        ## rms([3, 4]) = sqrt((9 + 16) / 2) = sqrt(12.5)
        self.assertAlmostEqual(
            compute_norms.compute_rms(numpy.array([3.0, 4.0])),
            numpy.sqrt(12.5),
        )

    def test_returns_float(
        self,
    ) -> None:
        self.assertIsInstance(
            compute_norms.compute_rms(numpy.array([1.0, 2.0])),
            float,
        )

    def test_sign_cancels_in_square(
        self,
    ) -> None:
        ## rms([-1, 1, -1, 1]) = 1.0
        self.assertAlmostEqual(
            compute_norms.compute_rms(numpy.array([-1.0, 1.0, -1.0, 1.0])),
            1.0,
        )

    def test_empty_array_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            compute_norms.compute_rms(numpy.array([]))


class TestComputePNormOfDifference(unittest.TestCase):

    def test_l2_norm(
        self,
    ):
        ## Euclidean distance
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[4, 5, 6],
            p_norm=2,
        )
        expected_output = numpy.sqrt((4 - 1)**2 + (5 - 2)**2 + (6 - 3)**2)
        self.assertAlmostEqual(
            array_output,
            expected_output,
            places=5,
        )
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[1, 2, 3],
            p_norm=2,
        )
        expected_output = 0
        self.assertEqual(
            array_output,
            expected_output,
        )
        with self.assertRaises(ValueError):
            compute_norms.compute_p_norm_of_difference(
                array_a=[],
                array_b=[1, 2, 3],
                p_norm=2,
            )

    def test_l1_norm(
        self,
    ):
        ## Manhattan distance
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[4, 5, 6],
            p_norm=1,
        )
        expected_output = 9.0  # sum of absolute differences
        self.assertEqual(
            array_output,
            expected_output,
        )
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[1, 2, 3],
            p_norm=1,
        )
        expected_output = 0
        self.assertEqual(
            array_output,
            expected_output,
        )

    def test_l0_norm(
        self,
    ):
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 0, 3],
            array_b=[1, 3, 3],
            p_norm=0,
        )
        expected_output = 1  # only one element differs (2 vs 3)
        self.assertEqual(
            array_output,
            expected_output,
        )
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[1, 2, 3],
            p_norm=0,
        )
        expected_output = 0
        self.assertEqual(
            array_output,
            expected_output,
        )

    def test_infinity_norm(
        self,
    ):
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[4, 5, 6],
            p_norm=numpy.inf,
        )
        expected_output = 3  # max(3, 3, 3)
        self.assertEqual(
            array_output,
            expected_output,
        )
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[1, 2, 3],
            p_norm=numpy.inf,
        )
        expected_output = 0
        self.assertEqual(
            array_output,
            expected_output,
        )

    def test_normalisation(
        self,
    ):
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[4, 5, 6],
            p_norm=1,
            normalise_by_length=True,
        )
        expected_output = ((4 - 1) + (5 - 2) + (6 - 3)) / 3
        self.assertAlmostEqual(
            array_output,
            expected_output,
            places=5,
        )
        array_output = compute_norms.compute_p_norm_of_difference(
            array_a=[1, 2, 3],
            array_b=[4, 5, 6],
            p_norm=2,
            normalise_by_length=True,
        )
        expected_output = numpy.sqrt((4 - 1)**2 + (5 - 2)**2 + (6 - 3)**2) / numpy.sqrt(3)
        self.assertAlmostEqual(
            array_output,
            expected_output,
            places=5,
        )

    def test_invalid_norm_order(
        self,
    ):
        with self.assertRaises(ValueError):
            compute_norms.compute_p_norm_of_difference(
                array_a=[1, 2, 3],
                array_b=[4, 5, 6],
                p_norm=-1,
            )
        with self.assertRaises(TypeError):
            compute_norms.compute_p_norm_of_difference(
                array_a=[1, 2, 3],
                array_b=[4, 5, 6],
                p_norm="invalid",  # pyright: ignore[reportArgumentType]
            )

    def test_identical_arrays(
        self,
    ):
        for norm_order in [0, 1, 2, numpy.inf]:
            array_output = compute_norms.compute_p_norm_of_difference(
                array_a=[1, 2, 3],
                array_b=[1, 2, 3],
                p_norm=norm_order,
            )
            expected_output = 0
            self.assertEqual(
                array_output,
                expected_output,
            )

    def test_empty_arrays(
        self,
    ):
        for norm_order in [0, 1, 2, numpy.inf]:
            with self.assertRaises(ValueError):
                compute_norms.compute_p_norm_of_difference(
                    array_a=[],
                    array_b=[1, 2, 3],
                    p_norm=norm_order,
                )

    def test_non_matching_array_shapes(
        self,
    ):
        with self.assertRaises(ValueError):
            compute_norms.compute_p_norm_of_difference(
                array_a=[1, 2, 3],
                array_b=[1, 2],
                p_norm=2,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
