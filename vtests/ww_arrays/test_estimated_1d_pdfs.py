## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import numpy

from matplotlib import ticker as mpl_ticker

## personal (remote)
from huginn import manage_log

## local
from jormi.ww_arrays import estimate_distributions
from jormi.ww_plots import (
    annotate_panel,
    manage_figure,
    style_figure,
)
from jormi.ww_types import box_positions

##
## === DATA TYPES
##


@dataclass(frozen=True)
class PDFScenario:
    label: str
    samples: numpy.ndarray[Any, numpy.dtype[Any]]


##
## === BINNING CONVERGENCE TEST
##


class TestEstimated1DPDFs:
    """Estimate and plot PDFs of several known distributions at a range of bin counts."""

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_samples: int = int(1e5)
        ## bin counts to test: stresses the estimator across resolutions
        self.bin_counts_to_test: list[int] = [5, 10, 50, 100]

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
                pdf_samples=pdf_scenario.samples,
                pdf_label=pdf_scenario.label,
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
        panel_grid[-1, 0].legend(
            loc="upper right",
            bbox_to_anchor=(1, 0.9),
        )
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
        random_generator =numpy.random.default_rng(seed=self.seed)
        ## each distribution is a different shape to stress the estimator
        return [
            PDFScenario(
                label="delta",
                samples=numpy.full(
                    self.num_samples,
                    10.0,
                ),
            ),
            PDFScenario(
                label="narrow normal",
                samples=random_generator.normal(
                    loc=10,
                    scale=1e-9,
                    size=self.num_samples,
                ),
            ),
            PDFScenario(
                label="uniform",
                samples=random_generator.uniform(
                    low=0,
                    high=1,
                    size=self.num_samples,
                ),
            ),
            PDFScenario(
                label="normal",
                samples=random_generator.normal(
                    loc=0,
                    scale=1,
                    size=self.num_samples,
                ),
            ),
            PDFScenario(
                label="exponential",
                samples=random_generator.exponential(
                    scale=1,
                    size=self.num_samples,
                ),
            ),
        ]

    def _plot_and_check_pdf(
        self,
        *,
        panel: manage_figure.Panel,
        pdf_samples: numpy.ndarray[Any, numpy.dtype[Any]],
        pdf_label: str,
    ) -> list[str]:
        failure_messages: list[str] = []
        for num_bins in self.bin_counts_to_test:
            try:
                pdf = estimate_distributions.estimate_pdf(
                    values=pdf_samples,
                    num_bins=num_bins,
                )
            except ValueError as error:
                failure_messages.append(f"{pdf_label} ({num_bins} bins): {error}")
                continue
            bin_centers = pdf.bin_centers
            estimated_pdf = pdf.densities
            if len(bin_centers) != num_bins:
                failure_messages.append(f"{pdf_label}: expected {num_bins} centers, got {len(bin_centers)}")
            panel.step(
                bin_centers,
                estimated_pdf,
                where="mid",
                label=f"{num_bins} bins",
            )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.95,
            y_pos_fraction=0.95,
            label=pdf_label,
            x_alignment=box_positions.Positions.Side.Right,
            y_alignment=box_positions.Positions.Side.Top,
        )
        panel.set_ylabel(r"PDF$(x)$")
        if pdf_label == "narrow normal":
            ## the narrow normal scenario spans a ~1e-9-wide range around its centre, so the
            ## default locator packs in far more decimal ticks than that range can show
            panel.xaxis.set_major_locator(mpl_ticker.MaxNLocator(nbins=4))
        return failure_messages


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestEstimated1DPDFs()
    test.run()

## } V-TEST
