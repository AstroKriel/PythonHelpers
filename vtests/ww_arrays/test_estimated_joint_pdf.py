## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path
from typing import Any

## third-party
import numpy

## personal (remote)
from huginn import manage_log

## local
from jormi.ww_arrays import estimate_distributions
from jormi.ww_plots import manage_figure, style_figure

##
## === HELPER FUNCTIONS
##


def sample_from_ellipse(
    num_samples: int,
    random_generator: numpy.random.Generator,
) -> tuple[numpy.ndarray[Any, numpy.dtype[Any]], numpy.ndarray[Any, numpy.dtype[Any]]]:
    x_center = 30
    y_center = 100
    semi_major_axis = 10
    semi_minor_axis = 3
    angle_deg = 90 / 2
    angle_rad = angle_deg * numpy.pi / 180
    x_samples = random_generator.normal(0, semi_major_axis, int(num_samples))
    y_samples = random_generator.normal(0, semi_minor_axis, int(num_samples))
    x_rotated = x_center + x_samples * numpy.cos(angle_rad) - y_samples * numpy.sin(angle_rad)
    y_rotated = y_center + x_samples * numpy.sin(angle_rad) + y_samples * numpy.cos(angle_rad)
    return x_rotated, y_rotated


def plot_joint_pdf(
    *,
    panel: manage_figure.Panel,
    densities: numpy.ndarray[Any, numpy.dtype[Any]],
    bin_centers_rows: numpy.ndarray[Any, numpy.dtype[Any]],
    bin_centers_cols: numpy.ndarray[Any, numpy.dtype[Any]],
    x_samples: numpy.ndarray[Any, numpy.dtype[Any]],
    y_samples: numpy.ndarray[Any, numpy.dtype[Any]],
    plot_samples: bool,
) -> None:
    panel.imshow(
        densities,
        extent=(
            bin_centers_cols.min(),
            bin_centers_cols.max(),
            bin_centers_rows.min(),
            bin_centers_rows.max(),
        ),
        origin="lower",
        aspect="auto",
        cmap="Blues",
    )
    if plot_samples:
        panel.scatter(
            x_samples,
            y_samples,
            color="red",
            s=3,
            alpha=1e-2,
        )
    panel.set_xlabel(r"$x$")
    panel.set_ylabel(r"$y$")
    panel.set_xlim((numpy.min(bin_centers_cols), numpy.max(bin_centers_cols)))
    panel.set_ylim((numpy.min(bin_centers_rows), numpy.max(bin_centers_rows)))


##
## === JOINT PDF TEST
##


class TestEstimatedJointPDF:
    """Estimate and plot the joint PDF of a rotated elliptical Gaussian sample."""

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_points: int = int(3e5)
        ## estimator parameters
        self.num_bins: int = int(1e2)
        self.smoothing_length: float = 2.0
        ## overlay raw samples on the joint PDF for debugging
        self.plot_samples: bool = False

    def run(
        self,
    ) -> None:
        random_generator =numpy.random.default_rng(seed=self.seed)
        x_samples, y_samples = sample_from_ellipse(
            num_samples=self.num_points,
            random_generator=random_generator,
        )
        figure, panel = manage_figure.create_figure(
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(width_fraction=0.6),
            ),
        )
        joint_pdf = estimate_distributions.estimate_joint_pdf(
            row_values=y_samples,
            col_values=x_samples,
            num_row_bins=self.num_bins,
            num_col_bins=self.num_bins,
            smoothing_length=self.smoothing_length,
        )
        densities = joint_pdf.densities
        bin_centers_rows = joint_pdf.row_centers
        bin_centers_cols = joint_pdf.col_centers
        plot_joint_pdf(
            panel=panel,
            densities=densities,
            bin_centers_rows=bin_centers_rows,
            bin_centers_cols=bin_centers_cols,
            x_samples=x_samples,
            y_samples=y_samples,
            plot_samples=self.plot_samples,
        )
        figure_path = Path(__file__).parent / "estimated_joint_pdf.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        manage_log.log_outcome(
            "Estimate joint PDF: figure saved.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestEstimatedJointPDF()
    test.run()

## } V-TEST
