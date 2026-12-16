## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from jormi.ww_plots import latex_labels

##
## === TEST SUITE
##


class Tests(unittest.TestCase):

    def test_label_wraps_content(
        self,
    ):
        latex_label = latex_labels.LatexLabel(content=r"\rho")
        self.assertEqual(latex_label.label, r"$\rho$")

    def test_combining_labels(
        self,
    ):
        field_latex_label = latex_labels.LatexLabel(content=r"\rho")
        combined_latex_label = latex_labels.LatexLabel(
            content=rf"\mathrm{{rms}}\big({field_latex_label.content}\big)",
        )
        self.assertEqual(combined_latex_label.label, r"$\mathrm{rms}\big(\rho\big)$")

    def test_rejects_empty_content(
        self,
    ):
        with self.assertRaises(ValueError):
            latex_labels.LatexLabel(content="")

    def test_rejects_content_with_dollar_sign(
        self,
    ):
        with self.assertRaises(ValueError):
            latex_labels.LatexLabel(content=r"$\rho$")

    def test_rejects_unbalanced_braces(
        self,
    ):
        with self.assertRaises(ValueError):
            latex_labels.LatexLabel(content=r"\mathrm{rms")


class TestFormatPowerOfTen(unittest.TestCase):

    def test_mantissa_and_exponent(
        self,
    ):
        self.assertEqual(
            latex_labels.format_power_of_ten(200_000).content,
            r"2 \times 10^{5}",
        )

    def test_trailing_zeros_are_dropped(
        self,
    ):
        self.assertEqual(
            latex_labels.format_power_of_ten(1_250).content,
            r"1.25 \times 10^{3}",
        )

    def test_unit_mantissa_is_dropped(
        self,
    ):
        self.assertEqual(
            latex_labels.format_power_of_ten(10_000).content,
            r"10^{4}",
        )

    def test_rounding_carries_into_the_exponent(
        self,
    ):
        self.assertEqual(
            latex_labels.format_power_of_ten(
                9_996,
                num_significant_digits=3,
            ).content,
            r"10^{4}",
        )

    def test_negative_and_small_values(
        self,
    ):
        self.assertEqual(
            latex_labels.format_power_of_ten(-0.00064).content,
            r"-6.4 \times 10^{-4}",
        )
        self.assertEqual(
            latex_labels.format_power_of_ten(-0.001).content,
            r"-10^{-3}",
        )

    def test_returns_a_latex_label(
        self,
    ):
        self.assertEqual(
            latex_labels.format_power_of_ten(64_000).label,
            r"$6.4 \times 10^{4}$",
        )

    def test_zero_raises(
        self,
    ):
        with self.assertRaises(ValueError):
            latex_labels.format_power_of_ten(0.0)


## } U-TEST
