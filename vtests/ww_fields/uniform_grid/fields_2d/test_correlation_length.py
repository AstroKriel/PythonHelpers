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

from matplotlib.patches import Circle as mpl_Circle
from numpy.typing import NDArray

## personal (remote)
from heimdall import bounds_types
from huginn import manage_log
from saga import (
    add_color,
    annotate_panel,
    box_positions,
    manage_figure,
    style_figure,
)

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays
from jormi.ww_fields.uniform_grid.fields_2d import (
    compute_spectra,
    domain_models,
    field_models,
    plot_fields,
)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class MeasuredLengths:
    """Over many random fields, for each true correlation length: the mean of the measured ones, and their spread."""

    means: NDArray[Any]
    spreads: NDArray[Any]


##
## === KNOWN CORRELATION LENGTHS
##


def compute_filter_length(
    *,
    correlation_length: float,
    cell_width: float,
) -> float:
    """
    Return the filter length, in cells, that gives a 2D random field the given correlation length.

    Filtering white noise with length `L` leaves the power `P(k) = exp(-(k L)^2)` in each mode, with `k` in cycles per
    length. In 2D its correlation length is `int P dk / int P k dk = sqrt(pi) L`, for a box without edges or cells.
    """
    filter_length = correlation_length / numpy.sqrt(numpy.pi)
    return float(filter_length / cell_width)


def compute_length_on_grid(
    *,
    correlation_length: float,
    domain: domain_models.UniformGridDomain_2D,
) -> float:
    """The same average as `compute_filter_length`, over only the waves that fit into the box and onto its cells."""
    filter_length = correlation_length / numpy.sqrt(numpy.pi)
    num_x0_cells, num_x1_cells = domain.resolution
    x0_cell_width, x1_cell_width = domain.cell_widths
    k0_values = numpy.fft.fftfreq(num_x0_cells, d=x0_cell_width)
    k1_values = numpy.fft.fftfreq(num_x1_cells, d=x1_cell_width)
    k0_grid, k1_grid = numpy.meshgrid(
        k0_values,
        k1_values,
        indexing="ij",
    )
    k_magnitudes = numpy.hypot(k0_grid, k1_grid)
    k_magnitudes = k_magnitudes[k_magnitudes > 0.0]
    mode_powers = numpy.exp(-(k_magnitudes * filter_length)**2)
    return float(numpy.sum(mode_powers / k_magnitudes) / numpy.sum(mode_powers))


##
## === CORRELATION LENGTH TEST
##


class TestCorrelationLength:
    """
    Smooth random noise so that its true correlation length is known, and measure that length back.

    The correlation length is the average wavelength of the field, so it spans about one bright and one dark patch. The
    figure shows the same noise before and after smoothing, with circles as wide as the true and the measured length.
    The check repeats this for many lengths and fields, since the length of a single field scatters. The measured length
    should equal the true one, except where the grid cannot hold the waves: a box leaves out waves
    longer than itself, and cells leave out waves shorter than two of them. The expected length accounts for both.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_cells: int = 256
        self.num_fields: int = 60
        ## in units of the side of the box
        self.correlation_lengths: list[float] = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
        ## the lengths of the fields that are drawn, well away from the size of a cell and of the box
        self.example_lengths: tuple[float, float] = (0.1, 0.3)
        ## pass criterion: the distance of each mean from the expected length, in errors of the mean
        self.max_num_sigmas: float = 4.0

    def run(
        self,
    ) -> None:
        ## the generators draw from the shared random state of numpy
        numpy.random.seed(self.seed)
        domain = self._build_domain()
        measured_lengths = self._measure_lengths(domain)
        expected_lengths = [
            compute_length_on_grid(
                correlation_length=_correlation_length,
                domain=domain,
            ) for _correlation_length in self.correlation_lengths
        ]
        mean_errors = measured_lengths.spreads / numpy.sqrt(self.num_fields)
        num_sigmas = numpy.abs(measured_lengths.means - numpy.array(expected_lengths)) / mean_errors
        largest_num_sigmas = float(numpy.max(num_sigmas))
        manage_log.log_note(f"largest miss = {largest_num_sigmas:.1f} errors of the mean")
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=3,
            panel_aspect_ratio=1.0,
        )
        original_sfield = self._generate_example_sfield(
            domain=domain,
            correlation_length=0.0,
        )
        self._plot_field(
            panel=panel_grid[0, 0],
            sfield_2d=original_sfield,
            title="original field",
        )
        for panel_index, example_length in enumerate(self.example_lengths, start=1):
            panel = panel_grid[0, panel_index]
            smoothed_sfield = self._generate_example_sfield(
                domain=domain,
                correlation_length=example_length,
            )
            self._plot_field(
                panel=panel,
                sfield_2d=smoothed_sfield,
                title=rf"smoothed with $\ell = {example_length}$",
            )
            self._plot_length_circles(
                panel=panel,
                true_length=example_length,
                measured_length=compute_spectra.compute_correlation_length(smoothed_sfield),
            )
        ## save before asserting, so a fail stays inspectable
        figure_path = Path(__file__).parent / "correlation_length.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        assert largest_num_sigmas < self.max_num_sigmas, (
            f"a measured length misses the expected one by {largest_num_sigmas:.1f} errors of the mean;"
            f" expected less than {self.max_num_sigmas}."
        )
        manage_log.log_outcome(
            "Correlation length: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _build_domain(
        self,
    ) -> domain_models.UniformGridDomain_2D:
        unit_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=1.0,
        )
        return domain_models.UniformGridDomain_2D(
            periodicity=(True, True),
            resolution=(self.num_cells, self.num_cells),
            domain_bounds=(unit_bounds, unit_bounds),
        )

    def _generate_random_sfield(
        self,
        *,
        domain: domain_models.UniformGridDomain_2D,
        correlation_length: float,
    ) -> field_models.ScalarField_2D:
        num_x0_cells, num_x1_cells = domain.resolution
        filter_length = compute_filter_length(
            correlation_length=correlation_length,
            cell_width=domain.cell_widths[0],
        )
        ## a 3D field that is one cell deep is a 2D field
        random_sarray_3d = generate_farrays.generate_gaussian_random_3d_sarray(
            resolution=(num_x0_cells, num_x1_cells, 1),
            filter_length=filter_length,
        )
        return field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=random_sarray_3d[:, :, 0],
            uniform_grid_domain_2d=domain,
            field_name="random",
            latex_label=r"f",
        )

    def _measure_lengths(
        self,
        domain: domain_models.UniformGridDomain_2D,
    ) -> MeasuredLengths:
        means: list[float] = []
        spreads: list[float] = []
        for correlation_length in self.correlation_lengths:
            field_lengths: list[float] = []
            for _ in range(self.num_fields):
                random_sfield = self._generate_random_sfield(
                    domain=domain,
                    correlation_length=correlation_length,
                )
                field_length = compute_spectra.compute_correlation_length(random_sfield)
                field_lengths.append(field_length)
            means.append(float(numpy.mean(field_lengths)))
            spreads.append(
                float(
                    numpy.std(
                        field_lengths,
                        ddof=1,
                    ),
                ),
            )
        return MeasuredLengths(
            means=numpy.array(means),
            spreads=numpy.array(spreads),
        )

    def _generate_example_sfield(
        self,
        *,
        domain: domain_models.UniformGridDomain_2D,
        correlation_length: float,
    ) -> field_models.ScalarField_2D:
        ## the same seed gives the same noise, so the fields differ only in how far they are smoothed
        numpy.random.seed(self.seed)
        return self._generate_random_sfield(
            domain=domain,
            correlation_length=correlation_length,
        )

    def _plot_field(
        self,
        *,
        panel: manage_figure.Panel,
        sfield_2d: field_models.ScalarField_2D,
        title: str,
    ) -> None:
        plot_fields.plot_2d_sfield(
            sfield_2d,
            panel=panel,
            palette_config=add_color.SequentialPaletteConfig(palette_name="cmr.arctic"),
            add_colorbar=False,
            label_axes=False,
        )
        panel.set_title(title)
        panel.set_xticks([])
        panel.set_yticks([])

    def _plot_length_circles(
        self,
        *,
        panel: manage_figure.Panel,
        true_length: float,
        measured_length: float,
    ) -> None:
        """Draw two circles with the same centre, as wide as the true and the measured correlation length."""
        lengths = (true_length, measured_length)
        linestyles = ("-", "--")
        colors = ("white", "red")
        for length, linestyle, color in zip(lengths, linestyles, colors, strict=True):
            circle = mpl_Circle(
                xy=(0.5, 0.5),
                radius=0.5 * length,
                fill=False,
                edgecolor=color,
                linestyle=linestyle,
                linewidth=1.2,
            )
            panel.add_patch(circle)
        legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=list(linestyles),
            labels=[f"true: {true_length:.3f}", f"measured: {measured_length:.3f}"],
            colors=list(colors),
            anchor_point_fraction=(0.5, 0.0),
            anchor_at_corner=box_positions.Positions.Edge.Bottom,
            line_width_pt=1.2,
            text_color="white",
            frame_alpha=0.8,
        )
        ## a dark box, so the white line shows
        legend.get_frame().set_facecolor("black")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestCorrelationLength()
    test.run()

## } V-TEST
