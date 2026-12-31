## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal
from heimdall import bounds_types, tolerance_types

## local
from jormi.ww_arrays import bin_types

##
## === TEST SUITES
##


class TestBins_Construction(unittest.TestCase):

    def test_rejects_invalid_bin_edges(
        self,
    ) -> None:
        invalid_bin_edges = [
            numpy.array([1.0]),
            numpy.array([0.0, 1.0, 1.0]),
            numpy.array([0.0, 2.0, 1.0]),
            numpy.array([0.0, numpy.nan, 2.0]),
            numpy.array([0.0, numpy.inf]),
        ]
        for bin_edges in invalid_bin_edges:
            with self.subTest(bin_edges=bin_edges):
                with self.assertRaises(ValueError):
                    bin_types.Bins(bin_edges=bin_edges)

    def test_rejects_non_1d_bin_edges(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            bin_types.Bins(bin_edges=numpy.ones((2, 3)))

    def test_bin_edges_cannot_be_edited(
        self,
    ) -> None:
        given_edges = numpy.array([0.0, 1.0, 2.0])
        bins = bin_types.Bins(bin_edges=given_edges)
        given_edges[0] = -5.0
        self.assertEqual(bins.bin_edges[0], 0.0)
        with self.assertRaises(ValueError):
            bins.bin_edges[0] = -5.0


class TestBins_Properties(unittest.TestCase):

    def test_uneven_bins(
        self,
    ) -> None:
        bins = bin_types.Bins(bin_edges=numpy.array([1.0, 2.0, 4.0, 8.0]))
        self.assertEqual(bins.num_bins, 3)
        numpy.testing.assert_array_equal(bins.bin_centers, [1.5, 3.0, 6.0])
        numpy.testing.assert_array_equal(bins.bin_widths, [1.0, 2.0, 4.0])
        self.assertEqual(
            bins.bounds,
            bounds_types.StrictlyIncreasingBounds(
                lower=1.0,
                upper=8.0,
            ),
        )

    def test_bin_indices(
        self,
    ) -> None:
        ## below, lowest edge, inside, inner edge, highest edge, above
        bins = bin_types.Bins(bin_edges=numpy.array([1.0, 2.0, 4.0, 8.0]))
        values = numpy.array([0.5, 1.0, 1.5, 2.0, 8.0, 9.0])
        numpy.testing.assert_array_equal(bins.get_bin_indices(values), [-1, 0, 0, 1, 2, 3])


class TestBins_FromUniformCenters(unittest.TestCase):

    def test_edges_lie_halfway_between_centers(
        self,
    ) -> None:
        bins = bin_types.Bins.from_uniform_centers(numpy.array([0.0, 1.0, 2.0]))
        numpy.testing.assert_allclose(bins.bin_edges, [-0.5, 0.5, 1.5, 2.5])

    def test_centers_survive_a_round_trip(
        self,
    ) -> None:
        for offset, width in [(0.0, 1.0), (10.0, 1e-9), (-3e5, 0.1), (1e-24, 1e-26)]:
            with self.subTest(
                    offset=offset,
                    width=width,
            ):
                original_edges = offset + width * numpy.arange(101)
                original_bins = bin_types.Bins(bin_edges=original_edges)
                bins = bin_types.Bins.from_uniform_centers(original_bins.bin_centers)
                numpy.testing.assert_allclose(
                    bins.bin_edges,
                    original_edges,
                    rtol=1e-14,
                    atol=1e-12 * width,
                )

    def test_rejects_uneven_centers(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "evenly spaced"):
            bin_types.Bins.from_uniform_centers(numpy.array([1.0, 2.0, 4.0]))

    def test_spacing_tolerance_sets_what_counts_as_even(
        self,
    ) -> None:
        bin_centers = numpy.array([0.0, 1.001, 2.0])
        with self.assertRaises(ValueError):
            bin_types.Bins.from_uniform_centers(bin_centers)
        bins = bin_types.Bins.from_uniform_centers(
            bin_centers,
            spacing_tolerance=tolerance_types.Tolerance(relative=1e-2),
        )
        numpy.testing.assert_allclose(bins.bin_centers, [0.0, 1.0, 2.0])

    def test_rejects_a_single_center(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            bin_types.Bins.from_uniform_centers(numpy.array([1.0]))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
