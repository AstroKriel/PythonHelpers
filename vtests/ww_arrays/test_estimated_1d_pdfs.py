## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
import functools

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import numpy

from matplotlib import ticker as mpl_ticker
from numpy.typing import NDArray
from scipy import stats as scipy_stats

## personal (remote)
from huginn import manage_log
from saga import (
    annotate_panel,
    box_positions,
    manage_figure,
    plot_data,
    style_figure,
)

## local
from jormi.ww_arrays import estimate_distributions

##
## === DATA TYPES
##


@dataclass(frozen=True)
class PDFScenario:
    """
    Samples drawn from a known distribution.

    Fields
    ---
    - `true_cdf_fn`:
        Probability of a value below each given one.

    - `true_pdf_fn`:
        `None` for a delta, whose density is infinite.
    """

    label: str
    samples: NDArray[Any]
    true_cdf_fn: Callable[[NDArray[Any]], NDArray[Any]]
    true_pdf_fn: Callable[[NDArray[Any]], NDArray[Any]] | None


##
## === KNOWN DISTRIBUTIONS
##

DELTA_VALUE: float = 10.0


def compute_delta_cdf(
    values: NDArray[Any],
) -> NDArray[Any]:
    return numpy.heaviside(values - DELTA_VALUE, 1.0)


def compute_true_bin_densities(
    *,
    pdf_scenario: PDFScenario,
    bin_edges: NDArray[Any],
) -> NDArray[Any]:
    """Compute the average of the true density over each bin, which is what a histogram estimates."""
    cumulative_probabilities = pdf_scenario.true_cdf_fn(bin_edges)
    return numpy.diff(cumulative_probabilities) / numpy.diff(bin_edges)


def plot_true_density(
    *,
    panel: manage_figure.Panel,
    pdf_scenario: PDFScenario,
) -> None:
    if pdf_scenario.true_pdf_fn is None:
        panel.axvline(
            x=DELTA_VALUE,
            color="black",
            ls="--",
        )
    else:
        x_values = numpy.linspace(
            start=numpy.min(pdf_scenario.samples),
            stop=numpy.max(pdf_scenario.samples),
            num=500,
        )
        true_densities = pdf_scenario.true_pdf_fn(x_values)
        panel.plot(
            x_values,
            numpy.log10(true_densities),
            color="black",
            ls="--",
            zorder=5,
        )


##
## === 1D PDF TEST
##


class TestEstimated1DPDFs:
    """
    Estimate the PDFs of samples from known distributions at a range of bin counts, and compare them with the true ones.

    Each estimated density is checked against the true density averaged over its bin. The number of samples in a bin
    scatters by about the square root of the number expected, so the allowed difference follows from the sample size.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_samples: int = int(1e5)
        ## bin counts to test: stresses the estimator across resolutions
        self.bin_counts_to_test: list[int] = [5, 10, 50, 100]
        ## allowed difference: multiples of the expected scatter, plus a few samples for bins that expect almost none
        self.num_allowed_sigmas: float = 5.0
        self.num_allowed_samples: float = 5.0

    def run(
        self,
    ) -> None:
        pdf_scenarios = self._generate_pdf_samples()
        num_pdfs = len(pdf_scenarios)
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=num_pdfs,
            num_panel_cols=1,
            panel_row_gap_pt=25.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(width_fraction=0.6),
            ),
        )
        failed_pdfs: list[str] = []
        for pdf_index, pdf_scenario in enumerate(pdf_scenarios):
            failure_messages = self._plot_and_check_pdf(
                panel=panel_grid[pdf_index, 0],
                pdf_scenario=pdf_scenario,
            )
            if failure_messages:
                for failure_message in failure_messages:
                    manage_log.log_outcome(
                        failure_message,
                        status=manage_log.OutcomeStatus.FAILURE,
                    )
                failed_pdfs.append(pdf_scenario.label)
            else:
                manage_log.log_outcome(
                    f"{pdf_scenario.label}",
                    status=manage_log.OutcomeStatus.SUCCESS,
                )
        self._add_legend(panel_grid[2, 0])
        panel_grid[-1, 0].set_xlabel(r"$x$")
        ## always save even on failure
        figure_path = Path(__file__).parent / "estimated_1d_pdfs.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        assert not failed_pdfs, f"test failed for the following distributions: {', '.join(failed_pdfs)}."
        manage_log.log_outcome(
            "Estimate 1D PDFs: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _generate_pdf_samples(
        self,
    ) -> list[PDFScenario]:
        random_generator = numpy.random.default_rng(seed=self.seed)
        delta_samples = numpy.full(self.num_samples, DELTA_VALUE)
        narrow_normal_samples = random_generator.normal(
            loc=10.0,
            scale=1e-9,
            size=self.num_samples,
        )
        uniform_samples = random_generator.uniform(
            low=0.0,
            high=1.0,
            size=self.num_samples,
        )
        normal_samples = random_generator.normal(
            loc=0.0,
            scale=1.0,
            size=self.num_samples,
        )
        exponential_samples = random_generator.exponential(
            scale=1.0,
            size=self.num_samples,
        )
        ## each distribution is a different shape to stress the estimator
        return [
            PDFScenario(
                label="delta",
                samples=delta_samples,
                true_cdf_fn=compute_delta_cdf,
                true_pdf_fn=None,
            ),
            PDFScenario(
                label="narrow normal",
                samples=narrow_normal_samples,
                true_cdf_fn=functools.partial(
                    scipy_stats.norm.cdf,
                    loc=10.0,
                    scale=1e-9,
                ),
                true_pdf_fn=functools.partial(
                    scipy_stats.norm.pdf,
                    loc=10.0,
                    scale=1e-9,
                ),
            ),
            PDFScenario(
                label="uniform",
                samples=uniform_samples,
                true_cdf_fn=scipy_stats.uniform.cdf,
                true_pdf_fn=scipy_stats.uniform.pdf,
            ),
            PDFScenario(
                label="normal",
                samples=normal_samples,
                true_cdf_fn=scipy_stats.norm.cdf,
                true_pdf_fn=scipy_stats.norm.pdf,
            ),
            PDFScenario(
                label="exponential",
                samples=exponential_samples,
                true_cdf_fn=scipy_stats.expon.cdf,
                true_pdf_fn=scipy_stats.expon.pdf,
            ),
        ]

    def _compute_allowed_differences(
        self,
        *,
        true_densities: NDArray[Any],
        bin_widths: NDArray[Any],
    ) -> NDArray[Any]:
        bin_probabilities = true_densities * bin_widths
        expected_scatter = numpy.sqrt(self.num_samples * bin_probabilities * (1.0 - bin_probabilities))
        allowed_num_samples = self.num_allowed_sigmas * expected_scatter + self.num_allowed_samples
        return allowed_num_samples / (self.num_samples * bin_widths)

    def _check_densities(
        self,
        *,
        pdf_scenario: PDFScenario,
        pdf: estimate_distributions.EstimatedPDF,
    ) -> str | None:
        """Return what is wrong with the densities, or `None` when they all match the true ones."""
        true_densities = compute_true_bin_densities(
            pdf_scenario=pdf_scenario,
            bin_edges=pdf.bins.bin_edges,
        )
        allowed_differences = self._compute_allowed_differences(
            true_densities=true_densities,
            bin_widths=pdf.bins.bin_widths,
        )
        differences = numpy.abs(pdf.densities - true_densities)
        relative_differences = differences / allowed_differences
        worst_bin_index = int(numpy.argmax(relative_differences))
        worst_relative_difference = relative_differences[worst_bin_index]
        worst_bin_center = pdf.bins.bin_centers[worst_bin_index]
        if worst_relative_difference > 1.0:
            return (
                f"{pdf_scenario.label} ({pdf.bins.num_bins} bins): the density at x={worst_bin_center:.6g}"
                f" should be {true_densities[worst_bin_index]:.3e};"
                f" got {pdf.densities[worst_bin_index]:.3e},"
                f" which is {worst_relative_difference:.1f} times the allowed difference away."
            )
        return None

    def _plot_and_check_pdf(
        self,
        *,
        panel: manage_figure.Panel,
        pdf_scenario: PDFScenario,
    ) -> list[str]:
        failure_messages: list[str] = []
        for bin_count_index, num_bins in enumerate(self.bin_counts_to_test):
            try:
                pdf = estimate_distributions.estimate_pdf(
                    values=pdf_scenario.samples,
                    num_bins=num_bins,
                )
            except ValueError as error:
                failure_messages.append(f"{pdf_scenario.label} ({num_bins} bins): {error}")
                continue
            if pdf.bins.num_bins != num_bins:
                failure_messages.append(
                    f"{pdf_scenario.label}: expected {num_bins} bins; got {pdf.bins.num_bins}.",
                )
            failure_message = self._check_densities(
                pdf_scenario=pdf_scenario,
                pdf=pdf,
            )
            if failure_message is not None:
                failure_messages.append(failure_message)
            plot_data.plot_pdf(
                panel=panel,
                bin_edges=pdf.bins.bin_edges,
                densities=pdf.densities,
                color=f"C{bin_count_index}",
                linewidth_pt=1.0,
            )
        plot_true_density(
            panel=panel,
            pdf_scenario=pdf_scenario,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.95,
            y_pos_fraction=0.95,
            label=pdf_scenario.label,
            x_alignment=box_positions.Positions.Side.Right,
            y_alignment=box_positions.Positions.Side.Top,
        )
        panel.set_ylabel(r"$\log_{10}(\mathrm{PDF})$")
        if pdf_scenario.label == "narrow normal":
            ## the narrow normal scenario spans a ~1e-9-wide range around its centre, so the
            ## default locator packs in far more decimal ticks than that range can show
            panel.xaxis.set_major_locator(mpl_ticker.MaxNLocator(nbins=4))
        if pdf_scenario.label == "uniform":
            ## the density is flat, so leave room for the label above it and the legend below
            panel.set_ylim((-0.35, 0.12))
        return failure_messages

    def _add_legend(
        self,
        panel: manage_figure.Panel,
    ) -> None:
        num_bin_counts = len(self.bin_counts_to_test)
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["--", *(["-"] * num_bin_counts)],
            labels=["true", *[f"{_num_bins} bins" for _num_bins in self.bin_counts_to_test]],
            colors=["black", *[f"C{_index}" for _index in range(num_bin_counts)]],
            anchor_point_fraction=(0.5, 0.35),
            anchor_at_corner=box_positions.Positions.Center.Center,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestEstimated1DPDFs()
    test.run()

## } V-TEST
