## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal
from heimdall import tolerance_types

## local
from jormi.ww_arrays import (
    bin_types,
    estimate_distributions,
    guard_nonfinite_values,
)

## simple normalised 1D PDF: 3 bins with uniform density 1/3; widths all 1 -> probability inside the bounds = 1
_PDF_BINS = bin_types.Bins(bin_edges=numpy.array([-0.5, 0.5, 1.5, 2.5]))
_PDF_DENSITIES = numpy.full(3, 1.0 / 3.0)

## simple normalised joint PDF: 2x2 uniform density 0.25
## all bin widths 1 -> all bin areas 1 -> probability inside the bounds = 0.25 * 4 = 1
_JOINT_PDF_ROW_BINS = bin_types.Bins(bin_edges=numpy.array([-0.5, 0.5, 1.5]))
_JOINT_PDF_COL_BINS = bin_types.Bins(bin_edges=numpy.array([-0.5, 0.5, 1.5]))
_JOINT_PDF_DENSITIES = numpy.full((2, 2), 0.25)

## edges at [-0.5, 0.5, 1.5] on both axes; pairs as (col value, row value):
## two inside both bounds, one below the col bounds only, one above the row bounds
## only, and one below both bounds
_OUTSIDE_COL_VALUES = numpy.array([0.0, 1.0, -5.0, 0.0, -5.0])
_OUTSIDE_ROW_VALUES = numpy.array([0.0, 1.0, 0.0, 9.0, -5.0])

_REGIONS = estimate_distributions.RegionsRelativeToBounds

##
## === TEST SUITES
##


class TestEstimatedPDF_Construction(unittest.TestCase):

    def test_valid_construction(
        self,
    ) -> None:
        pdf = estimate_distributions.EstimatedPDF(
            bins=_PDF_BINS,
            densities=_PDF_DENSITIES,
        )
        self.assertIsInstance(
            pdf,
            estimate_distributions.EstimatedPDF,
        )

    def test_rejects_mismatched_shapes(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedPDF(
                bins=_JOINT_PDF_ROW_BINS,
                densities=_PDF_DENSITIES,
            )

    def test_rejects_unnormalised_densities(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedPDF(
                bins=_PDF_BINS,
                densities=numpy.array([1.0, 1.0, 1.0]),
            )

    def test_rejects_negative_densities(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedPDF(
                bins=_PDF_BINS,
                densities=numpy.array([0.5, -0.5, 1.0]),
            )


class TestEstimatedPDF_Properties(unittest.TestCase):

    def _make_pdf(
        self,
    ) -> estimate_distributions.EstimatedPDF:
        return estimate_distributions.EstimatedPDF(
            bins=_PDF_BINS,
            densities=_PDF_DENSITIES,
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
            bins=_PDF_BINS,
            densities=numpy.array([0.5, 0.5, 0.0]),
        )
        self.assertTrue(numpy.isnan(pdf.log10_densities[2]))


class TestEstimatePDF_Inputs(unittest.TestCase):

    def test_rejects_non_finite_values(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_pdf(
                values=numpy.array([0.0, numpy.nan, 2.0]),
                num_bins=3,
            )

    def test_rejects_non_finite_weights(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_pdf(
                values=numpy.array([0.0, 1.0, 2.0]),
                weights=numpy.array([1.0, numpy.inf, 1.0]),
                num_bins=3,
            )

    def test_rejects_both_bins_and_num_bins(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_pdf(
                values=numpy.array([0.0, 1.0, 2.0]),
                bins=_PDF_BINS,
                num_bins=3,
            )

    def test_rejects_neither_bins_nor_num_bins(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_pdf(
                values=numpy.array([0.0, 1.0, 2.0]),
            )

    def test_equal_values_with_given_bins_fill_one_bin(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.full(4, 1.0),
            bins=_PDF_BINS,
        )
        numpy.testing.assert_allclose(
            pdf.densities,
            numpy.array([0.0, 1.0, 0.0]),
        )


class TestEstimatePDF_UnevenBins(unittest.TestCase):

    def test_densities_divide_by_each_bin_width(
        self,
    ) -> None:
        ## one value in the bin of width 1, three in the bin of width 9
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.array([1.5, 3.0, 5.0, 11.0]),
            bins=bin_types.Bins(bin_edges=numpy.array([1.0, 2.0, 11.0])),
        )
        numpy.testing.assert_allclose(pdf.densities, [1.0 / 4.0, 3.0 / 36.0])
        self.assertEqual(pdf.get_probability_outside_bounds(), 0.0)

    def test_joint_densities_divide_by_each_bin_area(
        self,
    ) -> None:
        ## one pair in the bin of area 1 * 2, one in the bin of area 9 * 2
        joint_pdf = estimate_distributions.estimate_joint_pdf(
            row_values=numpy.array([1.5, 5.0]),
            col_values=numpy.array([1.0, 1.0]),
            row_bins=bin_types.Bins(bin_edges=numpy.array([1.0, 2.0, 11.0])),
            col_bins=bin_types.Bins(bin_edges=numpy.array([0.0, 2.0])),
        )
        numpy.testing.assert_allclose(joint_pdf.densities, [[1.0 / 4.0], [1.0 / 36.0]])

    def test_rejects_bins_given_as_an_array(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            estimate_distributions.estimate_pdf(
                values=numpy.array([0.0, 1.0]),
                bins=numpy.array([0.0, 1.0, 2.0]),  # pyright: ignore[reportArgumentType]
            )


class TestEstimatePDF_NumBins(unittest.TestCase):

    def test_bins_start_and_end_at_the_data(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.array([1.0, 2.0, 4.0, 5.0]),
            num_bins=4,
        )
        numpy.testing.assert_allclose(pdf.bins.bin_edges, [1.0, 2.0, 3.0, 4.0, 5.0])
        numpy.testing.assert_allclose(pdf.bins.bin_centers, [1.5, 2.5, 3.5, 4.5])

    def test_evenly_spread_values_give_a_flat_pdf(
        self,
    ) -> None:
        ## 10 values in each of 4 bins, with the end values on the outermost edges
        values = numpy.linspace(
            start=0.0,
            stop=1.0,
            num=40,
        )
        pdf = estimate_distributions.estimate_pdf(
            values=values,
            num_bins=4,
        )
        numpy.testing.assert_allclose(pdf.densities, numpy.ones(4))

    def test_roundoff_leaves_no_value_outside(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=0)
        for num_bins in (2, 3, 7, 20, 100):
            for _ in range(50):
                values = random_generator.normal(
                    loc=3.0,
                    scale=0.1,
                    size=20,
                )
                pdf = estimate_distributions.estimate_pdf(
                    values=values,
                    num_bins=num_bins,
                )
                self.assertEqual(pdf.get_probability_outside_bounds(), 0.0)

    def test_joint_bins_start_and_end_at_the_data(
        self,
    ) -> None:
        joint_pdf = estimate_distributions.estimate_joint_pdf(
            row_values=numpy.array([0.0, 1.0, 2.0]),
            col_values=numpy.array([1.0, 3.0, 5.0]),
            num_row_bins=2,
            num_col_bins=4,
        )
        numpy.testing.assert_allclose(joint_pdf.row_bins.bin_edges, [0.0, 1.0, 2.0])
        numpy.testing.assert_allclose(joint_pdf.col_bins.bin_edges, [1.0, 2.0, 3.0, 4.0, 5.0])


class TestEstimatePDF_Delta(unittest.TestCase):

    def _assert_is_delta_at(
        self,
        *,
        pdf: estimate_distributions.EstimatedPDF,
        num_bins: int,
        delta_value: float,
    ) -> None:
        self.assertEqual(pdf.bins.num_bins, num_bins)
        self.assertEqual(int(numpy.count_nonzero(pdf.densities)), 1)
        self.assertEqual(float(pdf.bins.bin_centers[numpy.argmax(pdf.densities)]), delta_value)
        self.assertEqual(pdf.get_probability_outside_bounds(), 0.0)

    def test_equal_values_give_a_delta(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.full(4, 10.0),
            num_bins=5,
        )
        self._assert_is_delta_at(
            pdf=pdf,
            num_bins=5,
            delta_value=10.0,
        )

    def test_equal_values_give_a_delta_with_zero_tolerance(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.full(4, 10.0),
            num_bins=5,
            value_tolerance=tolerance_types.Tolerance(),
        )
        self._assert_is_delta_at(
            pdf=pdf,
            num_bins=5,
            delta_value=10.0,
        )

    def test_values_within_the_tolerance_all_fall_inside_the_bins(
        self,
    ) -> None:
        values_and_tolerances = [
            (numpy.array([-1e-9, 0.0, 1e-9]), tolerance_types.Tolerance(absolute=1e-8)),
            (numpy.array([-1e-9, 1e-9]), tolerance_types.Tolerance(absolute=1e-8)),
            (numpy.array([1.0, 1.001]), tolerance_types.Tolerance(relative=1e-2)),
        ]
        for values, value_tolerance in values_and_tolerances:
            for num_bins in (2, 3, 4, 5):
                with self.subTest(
                        values=values,
                        num_bins=num_bins,
                ):
                    pdf = estimate_distributions.estimate_pdf(
                        values=values,
                        num_bins=num_bins,
                        value_tolerance=value_tolerance,
                    )
                    self.assertEqual(pdf.get_probability_outside_bounds(), 0.0)

    def test_zero_values_give_a_delta(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.zeros(4),
            num_bins=5,
        )
        self._assert_is_delta_at(
            pdf=pdf,
            num_bins=5,
            delta_value=0.0,
        )

    def test_even_num_bins_center_a_bin_on_the_delta(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.full(4, 10.0),
            num_bins=4,
        )
        self._assert_is_delta_at(
            pdf=pdf,
            num_bins=4,
            delta_value=10.0,
        )

    def test_roundoff_within_tolerance_gives_a_delta(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=10.0 + numpy.array([0.0, 1e-14, 2e-14]),
            num_bins=5,
        )
        self.assertEqual(int(numpy.count_nonzero(pdf.densities)), 1)

    def test_zero_tolerance_bins_a_resolvable_spread(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=10.0 + numpy.array([0.0, 1e-9, 2e-9]),
            num_bins=3,
            value_tolerance=tolerance_types.Tolerance(),
        )
        self.assertEqual(int(numpy.count_nonzero(pdf.densities)), 3)

    def test_zero_tolerance_rejects_an_unresolvable_spread(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_pdf(
                values=numpy.array([10.0, numpy.nextafter(10.0, 11.0)]),
                num_bins=100,
                value_tolerance=tolerance_types.Tolerance(),
            )

    def test_joint_pdf_gives_a_delta_along_one_axis(
        self,
    ) -> None:
        joint_pdf = estimate_distributions.estimate_joint_pdf(
            row_values=numpy.array([0.0, 1.0, 2.0, 3.0]),
            col_values=numpy.full(4, 1.0),
            num_row_bins=3,
            num_col_bins=3,
        )
        col_has_weight = numpy.any(joint_pdf.densities > 0, axis=0)
        self.assertEqual(int(numpy.count_nonzero(col_has_weight)), 1)
        self.assertEqual(float(joint_pdf.col_bins.bin_centers[numpy.argmax(col_has_weight)]), 1.0)


class TestEstimatePDF_OutsideBounds(unittest.TestCase):

    def test_full_range_bins_have_nothing_outside(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.array([0.0, 1.0, 1.0, 2.0]),
            num_bins=3,
        )
        self.assertEqual(pdf.get_probability_outside_bounds(), 0.0)

    def test_values_outside_are_recorded_not_binned(
        self,
    ) -> None:
        ## edges at [-0.5, 0.5, 1.5, 2.5]: one value below, two above, five inside
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.array([-3.0, 0.0, 1.0, 1.0, 2.0, 2.0, 7.0, 9.0]),
            bins=_PDF_BINS,
        )
        self.assertAlmostEqual(pdf.get_probability_outside_bounds(region=_REGIONS.BELOW), 1.0 / 8.0)
        self.assertAlmostEqual(pdf.get_probability_outside_bounds(region=_REGIONS.ABOVE), 2.0 / 8.0)
        self.assertAlmostEqual(pdf.get_probability_outside_bounds(), 3.0 / 8.0)
        numpy.testing.assert_allclose(
            pdf.densities,
            numpy.array([1.0, 2.0, 2.0]) / 8.0,
        )

    def test_probabilities_outside_use_weights(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.array([-3.0, 1.0]),
            weights=numpy.array([3.0, 1.0]),
            bins=_PDF_BINS,
        )
        self.assertAlmostEqual(pdf.get_probability_outside_bounds(region=_REGIONS.BELOW), 0.75)
        self.assertAlmostEqual(pdf.get_probability_outside_bounds(region=_REGIONS.ABOVE), 0.0)

    def test_value_on_highest_edge_falls_in_last_bin(
        self,
    ) -> None:
        pdf = estimate_distributions.estimate_pdf(
            values=numpy.array([0.0, 2.5]),
            bins=_PDF_BINS,
        )
        self.assertEqual(pdf.get_probability_outside_bounds(region=_REGIONS.ABOVE), 0.0)
        self.assertAlmostEqual(pdf.densities[-1], 0.5)

    def test_rejects_all_values_outside(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_pdf(
                values=numpy.array([-3.0, 9.0]),
                bins=_PDF_BINS,
            )

    def test_asking_for_inside_raises(
        self,
    ) -> None:
        pdf = estimate_distributions.EstimatedPDF(
            bins=_PDF_BINS,
            densities=_PDF_DENSITIES,
        )
        with self.assertRaises(ValueError):
            pdf.get_probability_outside_bounds(region=_REGIONS.INSIDE)

    def test_construction_rejects_probabilities_that_break_normalisation(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedPDF(
                bins=_PDF_BINS,
                densities=_PDF_DENSITIES,
                probabilities_outside_bounds=estimate_distributions.ProbabilitiesOutsideBounds(
                    below=0.1,
                    above=0.0,
                ),
            )

    def test_construction_rejects_negative_probabilities(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedPDF(
                bins=_PDF_BINS,
                densities=_PDF_DENSITIES * 1.1,
                probabilities_outside_bounds=estimate_distributions.ProbabilitiesOutsideBounds(
                    below=0.0,
                    above=-0.1,
                ),
            )

    def test_probabilities_outside_reject_values_above_one(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.ProbabilitiesOutsideBounds(
                below=1.5,
                above=0.0,
            )

    def test_construction_rejects_probabilities_of_the_wrong_type(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            estimate_distributions.EstimatedPDF(
                bins=_PDF_BINS,
                densities=_PDF_DENSITIES,
                probabilities_outside_bounds={_REGIONS.BELOW: 0.0},  # pyright: ignore[reportArgumentType]
            )


class TestEstimatedJointPDF_Construction(unittest.TestCase):

    def test_valid_construction(
        self,
    ) -> None:
        joint_pdf = estimate_distributions.EstimatedJointPDF(
            row_bins=_JOINT_PDF_ROW_BINS,
            col_bins=_JOINT_PDF_COL_BINS,
            densities=_JOINT_PDF_DENSITIES,
        )
        self.assertIsInstance(
            joint_pdf,
            estimate_distributions.EstimatedJointPDF,
        )

    def test_rejects_non_2d_densities(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedJointPDF(
                row_bins=_JOINT_PDF_ROW_BINS,
                col_bins=_JOINT_PDF_COL_BINS,
                densities=numpy.array([0.25, 0.25, 0.25, 0.25]),
            )

    def test_rejects_wrong_shape_densities(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            estimate_distributions.EstimatedJointPDF(
                row_bins=_JOINT_PDF_ROW_BINS,
                col_bins=_JOINT_PDF_COL_BINS,
                densities=numpy.full((3, 3), 1.0 / 9.0),
            )

    def test_rejects_unnormalised_densities(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedJointPDF(
                row_bins=_JOINT_PDF_ROW_BINS,
                col_bins=_JOINT_PDF_COL_BINS,
                densities=numpy.ones((2, 2)),
            )

    def test_rejects_negative_densities(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedJointPDF(
                row_bins=_JOINT_PDF_ROW_BINS,
                col_bins=_JOINT_PDF_COL_BINS,
                densities=numpy.array([[0.5, -0.25], [0.5, 0.25]]),
            )


class TestEstimateJointPDF_Inputs(unittest.TestCase):

    def test_each_axis_takes_its_own_num_bins(
        self,
    ) -> None:
        joint_pdf = estimate_distributions.estimate_joint_pdf(
            row_values=numpy.array([0.0, 1.0, 2.0, 3.0]),
            col_values=numpy.array([0.0, 1.0, 2.0, 3.0]),
            num_row_bins=2,
            num_col_bins=4,
        )
        self.assertEqual(joint_pdf.row_bins.num_bins, 2)
        self.assertEqual(joint_pdf.col_bins.num_bins, 4)

    def test_each_axis_takes_bins_or_num_bins(
        self,
    ) -> None:
        joint_pdf = estimate_distributions.estimate_joint_pdf(
            row_values=numpy.array([0.0, 1.0]),
            col_values=numpy.array([0.0, 1.0]),
            row_bins=_JOINT_PDF_ROW_BINS,
            num_col_bins=3,
        )
        self.assertEqual(joint_pdf.row_bins.num_bins, 2)
        self.assertEqual(joint_pdf.col_bins.num_bins, 3)

    def test_rejects_both_bins_and_num_bins_on_an_axis(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_joint_pdf(
                row_values=numpy.array([0.0, 1.0]),
                col_values=numpy.array([0.0, 1.0]),
                row_bins=_JOINT_PDF_ROW_BINS,
                num_row_bins=2,
                num_col_bins=2,
            )

    def test_rejects_an_axis_without_bins_or_num_bins(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_joint_pdf(
                row_values=numpy.array([0.0, 1.0]),
                col_values=numpy.array([0.0, 1.0]),
                row_bins=_JOINT_PDF_ROW_BINS,
            )

    def test_rejects_a_zero_smoothing_length(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_joint_pdf(
                row_values=numpy.array([0.0, 1.0, 2.0]),
                col_values=numpy.array([0.0, 1.0, 2.0]),
                num_row_bins=3,
                num_col_bins=3,
                smoothing_length=0.0,
            )


class TestEstimateJointPDF_OutsideBounds(unittest.TestCase):

    def _make_joint_pdf(
        self,
        smoothing_length: float | None = None,
    ) -> estimate_distributions.EstimatedJointPDF:
        return estimate_distributions.estimate_joint_pdf(
            row_values=_OUTSIDE_ROW_VALUES,
            col_values=_OUTSIDE_COL_VALUES,
            row_bins=_JOINT_PDF_ROW_BINS,
            col_bins=_JOINT_PDF_COL_BINS,
            smoothing_length=smoothing_length,
        )

    def test_full_range_bins_have_nothing_outside(
        self,
    ) -> None:
        joint_pdf = estimate_distributions.estimate_joint_pdf(
            row_values=_OUTSIDE_ROW_VALUES,
            col_values=_OUTSIDE_COL_VALUES,
            num_row_bins=4,
            num_col_bins=4,
        )
        self.assertEqual(joint_pdf.get_probability_outside_bounds(), 0.0)

    def test_probability_for_both_regions_given(
        self,
    ) -> None:
        joint_pdf = self._make_joint_pdf()
        self.assertAlmostEqual(
            joint_pdf.get_probability_outside_bounds(
                row_region=_REGIONS.INSIDE,
                col_region=_REGIONS.BELOW,
            ),
            1.0 / 5.0,
        )
        self.assertAlmostEqual(
            joint_pdf.get_probability_outside_bounds(
                row_region=_REGIONS.ABOVE,
                col_region=_REGIONS.INSIDE,
            ),
            1.0 / 5.0,
        )
        self.assertAlmostEqual(
            joint_pdf.get_probability_outside_bounds(
                row_region=_REGIONS.BELOW,
                col_region=_REGIONS.BELOW,
            ),
            1.0 / 5.0,
        )
        self.assertAlmostEqual(
            joint_pdf.get_probability_outside_bounds(
                row_region=_REGIONS.ABOVE,
                col_region=_REGIONS.ABOVE,
            ),
            0.0,
        )

    def test_probability_for_one_region_counts_any_region_on_the_other_axis(
        self,
    ) -> None:
        ## the pair below both bounds counts towards both axes
        joint_pdf = self._make_joint_pdf()
        self.assertAlmostEqual(joint_pdf.get_probability_outside_bounds(row_region=_REGIONS.BELOW), 1.0 / 5.0)
        self.assertAlmostEqual(joint_pdf.get_probability_outside_bounds(row_region=_REGIONS.ABOVE), 1.0 / 5.0)
        self.assertAlmostEqual(joint_pdf.get_probability_outside_bounds(col_region=_REGIONS.BELOW), 2.0 / 5.0)
        self.assertAlmostEqual(joint_pdf.get_probability_outside_bounds(col_region=_REGIONS.ABOVE), 0.0)

    def test_probability_for_no_region_counts_each_pair_once(
        self,
    ) -> None:
        joint_pdf = self._make_joint_pdf()
        self.assertAlmostEqual(joint_pdf.get_probability_outside_bounds(), 3.0 / 5.0)

    def test_probability_for_one_region_matches_the_1d_pdf(
        self,
    ) -> None:
        joint_pdf = self._make_joint_pdf()
        row_pdf = estimate_distributions.estimate_pdf(
            values=_OUTSIDE_ROW_VALUES,
            bins=_JOINT_PDF_ROW_BINS,
        )
        for _region in (_REGIONS.BELOW, _REGIONS.ABOVE):
            self.assertAlmostEqual(
                joint_pdf.get_probability_outside_bounds(row_region=_region),
                row_pdf.get_probability_outside_bounds(region=_region),
            )

    def test_values_outside_are_not_binned(
        self,
    ) -> None:
        joint_pdf = self._make_joint_pdf()
        numpy.testing.assert_allclose(
            joint_pdf.densities,
            numpy.array([[1.0, 0.0], [0.0, 1.0]]) / 5.0,
        )

    def test_smoothing_keeps_the_probability_inside_the_bounds(
        self,
    ) -> None:
        joint_pdf = self._make_joint_pdf(smoothing_length=1.0)
        self.assertAlmostEqual(
            float(numpy.sum(joint_pdf.densities)),
            2.0 / 5.0,
        )

    def test_rejects_all_values_outside(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.estimate_joint_pdf(
                row_values=numpy.array([0.0, 0.0]),
                col_values=numpy.array([-5.0, 9.0]),
                row_bins=_JOINT_PDF_ROW_BINS,
                col_bins=_JOINT_PDF_COL_BINS,
            )

    def test_asking_for_inside_both_raises(
        self,
    ) -> None:
        joint_pdf = self._make_joint_pdf()
        with self.assertRaises(ValueError):
            joint_pdf.get_probability_outside_bounds(
                row_region=_REGIONS.INSIDE,
                col_region=_REGIONS.INSIDE,
            )

    def test_rejects_non_member_region(
        self,
    ) -> None:
        joint_pdf = self._make_joint_pdf()
        with self.assertRaises(TypeError):
            joint_pdf.get_probability_outside_bounds(
                row_region="below",  # pyright: ignore[reportArgumentType]
            )

    def test_construction_without_probabilities_has_nothing_outside(
        self,
    ) -> None:
        joint_pdf = estimate_distributions.EstimatedJointPDF(
            row_bins=_JOINT_PDF_ROW_BINS,
            col_bins=_JOINT_PDF_COL_BINS,
            densities=_JOINT_PDF_DENSITIES,
        )
        self.assertEqual(joint_pdf.get_probability_outside_bounds(), 0.0)

    def _make_probabilities_outside_joint_bounds(
        self,
        *,
        probability_below_row_bounds_only: float,
    ) -> estimate_distributions.ProbabilitiesOutsideJointBounds:
        probabilities = {
            _joint_region: 0.0
            for _joint_region in
            estimate_distributions.RegionRelativeToJointBounds.get_regions_outside_bounds()
        }
        region_below_row_bounds_only = estimate_distributions.RegionRelativeToJointBounds(
            row_region=_REGIONS.BELOW,
            col_region=_REGIONS.INSIDE,
        )
        probabilities[region_below_row_bounds_only] = probability_below_row_bounds_only
        return estimate_distributions.ProbabilitiesOutsideJointBounds(probabilities=probabilities)

    def test_construction_rejects_probabilities_that_break_normalisation(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedJointPDF(
                row_bins=_JOINT_PDF_ROW_BINS,
                col_bins=_JOINT_PDF_COL_BINS,
                densities=_JOINT_PDF_DENSITIES,
                probabilities_outside_joint_bounds=self._make_probabilities_outside_joint_bounds(
                    probability_below_row_bounds_only=0.5,
                ),
            )

    def test_construction_rejects_negative_probabilities(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            estimate_distributions.EstimatedJointPDF(
                row_bins=_JOINT_PDF_ROW_BINS,
                col_bins=_JOINT_PDF_COL_BINS,
                densities=_JOINT_PDF_DENSITIES * 1.1,
                probabilities_outside_joint_bounds=self._make_probabilities_outside_joint_bounds(
                    probability_below_row_bounds_only=-0.1,
                ),
            )

    def test_construction_rejects_missing_regions(
        self,
    ) -> None:
        region_below_both_bounds = estimate_distributions.RegionRelativeToJointBounds(
            row_region=_REGIONS.BELOW,
            col_region=_REGIONS.BELOW,
        )
        with self.assertRaises(ValueError):
            estimate_distributions.ProbabilitiesOutsideJointBounds(
                probabilities={region_below_both_bounds: 0.0},
            )

    def test_probabilities_cannot_change_after_construction(
        self,
    ) -> None:
        probabilities_outside_joint_bounds = self._make_probabilities_outside_joint_bounds(
            probability_below_row_bounds_only=0.0,
        )
        region_below_both_bounds = estimate_distributions.RegionRelativeToJointBounds(
            row_region=_REGIONS.BELOW,
            col_region=_REGIONS.BELOW,
        )
        probabilities = probabilities_outside_joint_bounds.probabilities
        with self.assertRaises(TypeError):
            probabilities[region_below_both_bounds] = 5.0  # pyright: ignore[reportIndexIssue]


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
