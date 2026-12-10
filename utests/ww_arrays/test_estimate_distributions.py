## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays import estimate_distributions, guard_nonfinite_values

## simple normalised 1D PDF: 3 bins at [0, 1, 2] with uniform density 1/3
## edges at [-0.5, 0.5, 1.5, 2.5] -> widths all 1 -> integral = 1
_PDF_BIN_CENTERS = numpy.array([0.0, 1.0, 2.0])
_PDF_DENSITIES = numpy.full(3, 1.0 / 3.0)

## simple normalised 2D JPDF: 2x2 uniform density 0.25
## all bin widths 1 -> all bin areas 1 -> integral = 0.25 * 4 = 1
_JPDF_ROW_CENTERS = numpy.array([0.0, 1.0])
_JPDF_COL_CENTERS = numpy.array([0.0, 1.0])
_JPDF_DENSITIES = numpy.full((2, 2), 0.25)

##
## === TEST SUITES
##


class TestEstimatedPDF_Construction(unittest.TestCase):

    def test_valid_construction(
        self,
    ) -> None:
        pdf = estimate_distributions.EstimatedPDF(
            bin_centers=_PDF_BIN_CENTERS,
            densities=_PDF_DENSITIES,
        )
        self.assertIsInstance(
            pdf,
            estimate_distributions.EstimatedPDF,
        )

    def test_rejects_non_1d_bin_centers(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedPDF(
                bin_centers=numpy.ones((2, 3)),
                densities=_PDF_DENSITIES,
            )

    def test_rejects_non_finite_bin_centers(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedPDF(
                bin_centers=numpy.array([0.0, numpy.nan, 2.0]),
                densities=_PDF_DENSITIES,
            )

    def test_rejects_mismatched_shapes(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedPDF(
                bin_centers=numpy.array([0.0, 1.0]),
                densities=_PDF_DENSITIES,
            )

    def test_rejects_unnormalised_densities(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedPDF(
                bin_centers=_PDF_BIN_CENTERS,
                densities=numpy.array([1.0, 1.0, 1.0]),
            )


class TestEstimatedPDF_Properties(unittest.TestCase):

    def _make_pdf(
        self,
    ) -> estimate_distributions.EstimatedPDF:
        return estimate_distributions.EstimatedPDF(
            bin_centers=_PDF_BIN_CENTERS,
            densities=_PDF_DENSITIES,
        )

    def test_bin_edges_length(
        self,
    ) -> None:
        pdf = self._make_pdf()
        self.assertEqual(
            len(pdf.bin_edges),
            len(_PDF_BIN_CENTERS) + 1,
        )

    def test_bounds_lower_less_than_upper(
        self,
    ) -> None:
        pdf = self._make_pdf()
        lower, upper = pdf.bounds
        self.assertLess(
            lower,
            upper,
        )

    def test_bounds_are_floats(
        self,
    ) -> None:
        pdf = self._make_pdf()
        lower, upper = pdf.bounds
        self.assertIsInstance(lower, float)
        self.assertIsInstance(upper, float)

    def test_resolution_equals_num_bins(
        self,
    ) -> None:
        pdf = self._make_pdf()
        self.assertEqual(
            pdf.resolution,
            len(_PDF_BIN_CENTERS),
        )

    def test_log10_densities_matches_safe_log10_of_densities(
        self,
    ) -> None:
        pdf = self._make_pdf()
        numpy.testing.assert_array_equal(
            pdf.log10_densities,
            guard_nonfinite_values.compute_safe_log10(_PDF_DENSITIES),
        )

    def test_log10_densities_is_nan_where_density_is_zero(
        self,
    ) -> None:
        pdf = estimate_distributions.EstimatedPDF(
            bin_centers=_PDF_BIN_CENTERS,
            densities=numpy.array([0.5, 0.5, 0.0]),
        )
        self.assertTrue(numpy.isnan(pdf.log10_densities[2]))


class TestEstimatedJPDF_Construction(unittest.TestCase):

    def test_valid_construction(
        self,
    ) -> None:
        jpdf = estimate_distributions.EstimatedJPDF(
            row_centers=_JPDF_ROW_CENTERS,
            col_centers=_JPDF_COL_CENTERS,
            densities=_JPDF_DENSITIES,
        )
        self.assertIsInstance(
            jpdf,
            estimate_distributions.EstimatedJPDF,
        )

    def test_rejects_non_1d_row_centers(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedJPDF(
                row_centers=numpy.ones((2, 2)),
                col_centers=_JPDF_COL_CENTERS,
                densities=_JPDF_DENSITIES,
            )

    def test_rejects_non_finite_col_centers(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedJPDF(
                row_centers=_JPDF_ROW_CENTERS,
                col_centers=numpy.array([0.0, numpy.nan]),
                densities=_JPDF_DENSITIES,
            )

    def test_rejects_non_2d_densities(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedJPDF(
                row_centers=_JPDF_ROW_CENTERS,
                col_centers=_JPDF_COL_CENTERS,
                densities=numpy.array([0.25, 0.25, 0.25, 0.25]),
            )

    def test_rejects_wrong_shape_densities(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedJPDF(
                row_centers=_JPDF_ROW_CENTERS,
                col_centers=_JPDF_COL_CENTERS,
                densities=numpy.full((3, 3), 1.0 / 9.0),
            )

    def test_rejects_unnormalised_densities(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedJPDF(
                row_centers=_JPDF_ROW_CENTERS,
                col_centers=_JPDF_COL_CENTERS,
                densities=numpy.ones((2, 2)),
            )


class TestEstimatedJPDF_Properties(unittest.TestCase):

    def _make_jpdf(
        self,
    ) -> estimate_distributions.EstimatedJPDF:
        return estimate_distributions.EstimatedJPDF(
            row_centers=_JPDF_ROW_CENTERS,
            col_centers=_JPDF_COL_CENTERS,
            densities=_JPDF_DENSITIES,
        )

    def test_row_edges_length(
        self,
    ) -> None:
        jpdf = self._make_jpdf()
        self.assertEqual(
            len(jpdf.row_edges),
            len(_JPDF_ROW_CENTERS) + 1,
        )

    def test_col_edges_length(
        self,
    ) -> None:
        jpdf = self._make_jpdf()
        self.assertEqual(
            len(jpdf.col_edges),
            len(_JPDF_COL_CENTERS) + 1,
        )

    def test_bounds_col_lower_less_than_upper(
        self,
    ) -> None:
        jpdf = self._make_jpdf()
        (col_lower, col_upper), _ = jpdf.bounds
        self.assertLess(
            col_lower,
            col_upper,
        )

    def test_bounds_row_lower_less_than_upper(
        self,
    ) -> None:
        jpdf = self._make_jpdf()
        _, (row_lower, row_upper) = jpdf.bounds
        self.assertLess(
            row_lower,
            row_upper,
        )

    def test_resolution_matches_centers(
        self,
    ) -> None:
        jpdf = self._make_jpdf()
        self.assertEqual(
            jpdf.resolution,
            (len(_JPDF_ROW_CENTERS), len(_JPDF_COL_CENTERS)),
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
