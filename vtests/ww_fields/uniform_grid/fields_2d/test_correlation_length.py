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
from jormi import ww_lists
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
class BoxShape:
    """A box whose cells are square; `num_cells` along each axis sets its length, in units of the shortest side."""

    num_cells: tuple[int, int]
    label: str
    color: str


@dataclass(frozen=True)
class MeasuredLengths:
    """Over many random fields, for each chosen correlation length: the measured mean, the spread, and the error of the mean."""

    means: NDArray[Any]
    spreads: NDArray[Any]
    mean_errors: NDArray[Any]


##
## === KNOWN CORRELATION LENGTHS
##


def compute_filter_length(
    *,
    correlation_length: float,
    cell_width: float,
) -> float:
    """
    Return the filter length, in cells, that gives a 2D random field the chosen correlation length.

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
    Make random fields with a chosen correlation length `ell`, and measure it back.

    `ell` is an average wavelength, so it spans about one bright and one dark patch of the field.

    The chosen length holds for a field without edges or cells. A box leaves out waves longer than itself, and cells
    leave out waves shorter than two of them, so the measured length must shift from the chosen one as the waves
    that are left predict, and agree with it in between.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_fields: int = 60
        ## in units of the shortest side of the box
        self.correlation_lengths: list[float] = [0.02, 0.03, 0.05, 0.1, 0.2, 0.4]
        self.box_shapes: list[BoxShape] = [
            BoxShape(num_cells=(256, 256), label=r"$1 \times 1$ box", color="orangered"),
            BoxShape(num_cells=(512, 256), label=r"$2 \times 1$ box", color="royalblue"),
        ]
        ## the lengths of the two fields that are drawn
        self.example_lengths: tuple[float, float] = (0.05, 0.2)
        ## pass criterion: the distance of each mean from its prediction, in errors of the mean
        self.max_num_sigmas: float = 4.0

    def run(
        self,
    ) -> None:
        ## the generators draw from the shared random state of numpy
        numpy.random.seed(self.seed)
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=2,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        for panel_index, example_length in enumerate(self.example_lengths):
            self._plot_example_field(
                panel=panel_grid[0, panel_index],
                correlation_length=example_length,
            )
        failed_boxes: list[str] = []
        for box_shape in self.box_shapes:
            box_passed = self._test_box_shape(
                length_panel=panel_grid[1, 0],
                ratio_panel=panel_grid[1, 1],
                box_shape=box_shape,
            )
            if not box_passed:
                failed_boxes.append(box_shape.label)
        self._annotate_measurement_panels(
            length_panel=panel_grid[1, 0],
            ratio_panel=panel_grid[1, 1],
        )
        ## save before asserting, so a fail stays inspectable
        figure_path = Path(__file__).parent / "correlation_length.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        assert not failed_boxes, f"test failed for: {ww_lists.format_list_as_string(elems=failed_boxes)}."
        manage_log.log_outcome(
            "Correlation length: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _build_domain(
        self,
        box_shape: BoxShape,
    ) -> domain_models.UniformGridDomain_2D:
        num_x0_cells, num_x1_cells = box_shape.num_cells
        cell_width = 1.0 / min(box_shape.num_cells)
        x0_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=num_x0_cells * cell_width,
        )
        x1_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=num_x1_cells * cell_width,
        )
        return domain_models.UniformGridDomain_2D(
            periodicity=(True, True),
            resolution=box_shape.num_cells,
            domain_bounds=(x0_bounds, x1_bounds),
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

    def _plot_example_field(
        self,
        *,
        panel: manage_figure.Panel,
        correlation_length: float,
    ) -> None:
        """One random field, with a bar as long as its chosen correlation length."""
        domain = self._build_domain(self.box_shapes[0])
        random_sfield = self._generate_random_sfield(
            domain=domain,
            correlation_length=correlation_length,
        )
        plot_fields.plot_2d_sfield(
            random_sfield,
            panel=panel,
            palette_config=add_color.SequentialPaletteConfig(palette_name="cmr.arctic"),
            add_colorbar=False,
            label_axes=False,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=rf"bar: chosen $\ell = {correlation_length}$",
            y_alignment=box_positions.Positions.Side.Top,
            box_alpha=0.8,
        )
        panel.plot(
            [0.5 - 0.5 * correlation_length, 0.5 + 0.5 * correlation_length],
            [0.5, 0.5],
            color="gold",
            lw=4.0,
            solid_capstyle="butt",
        )
        panel.set_xticks([])
        panel.set_yticks([])

    def _test_box_shape(
        self,
        *,
        length_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
        box_shape: BoxShape,
    ) -> bool:
        domain = self._build_domain(box_shape)
        measured_lengths = self._measure_lengths(domain)
        predicted_lengths = numpy.array(
            [
                compute_length_on_grid(
                    correlation_length=_correlation_length,
                    domain=domain,
                ) for _correlation_length in self.correlation_lengths
            ],
        )
        num_sigmas = numpy.abs(measured_lengths.means - predicted_lengths) / measured_lengths.mean_errors
        largest_num_sigmas = float(numpy.max(num_sigmas))
        manage_log.log_note(f"{box_shape.label}: largest miss = {largest_num_sigmas:.1f} errors of the mean")
        self._plot_measured_lengths(
            length_panel=length_panel,
            ratio_panel=ratio_panel,
            box_shape=box_shape,
            domain=domain,
            measured_lengths=measured_lengths,
        )
        return largest_num_sigmas < self.max_num_sigmas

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
            spreads.append(float(numpy.std(field_lengths, ddof=1)))
        return MeasuredLengths(
            means=numpy.array(means),
            spreads=numpy.array(spreads),
            mean_errors=numpy.array(spreads) / numpy.sqrt(self.num_fields),
        )

    def _plot_measured_lengths(
        self,
        *,
        length_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
        box_shape: BoxShape,
        domain: domain_models.UniformGridDomain_2D,
        measured_lengths: MeasuredLengths,
    ) -> None:
        """On the left, bars show the spread between fields; on the right, the error of the mean."""
        chosen_lengths = numpy.array(self.correlation_lengths)
        length_panel.errorbar(
            x=chosen_lengths,
            y=measured_lengths.means,
            yerr=measured_lengths.spreads,
            fmt="o",
            color=box_shape.color,
        )
        ratio_panel.errorbar(
            x=chosen_lengths,
            y=measured_lengths.means / chosen_lengths,
            yerr=measured_lengths.mean_errors / chosen_lengths,
            fmt="o",
            color=box_shape.color,
        )
        curve_lengths = numpy.geomspace(
            start=0.01,
            stop=0.6,
            num=60,
        )
        curve_ratios = [
            compute_length_on_grid(
                correlation_length=float(_curve_length),
                domain=domain,
            ) / float(_curve_length) for _curve_length in curve_lengths
        ]
        annotate_panel.overlay_curve(
            panel=ratio_panel,
            x_values=curve_lengths,
            y_values=curve_ratios,
            color=box_shape.color,
            linestyle="--",
        )

    def _annotate_measurement_panels(
        self,
        *,
        length_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
    ) -> None:
        length_labels = [str(_correlation_length) for _correlation_length in self.correlation_lengths]
        for panel in (length_panel, ratio_panel):
            panel.set_xscale("log")
            panel.set_xlim((0.015, 0.55))
            panel.set_xlabel(r"chosen $\ell$")
            panel.set_xticks(self.correlation_lengths, labels=length_labels)
            panel.set_xticks([], minor=True)
        length_panel.set_yscale("log")
        length_panel.set_yticks(self.correlation_lengths, labels=length_labels)
        length_panel.set_yticks([], minor=True)
        length_panel.set_ylim((0.015, 0.55))
        length_panel.set_ylabel(r"measured $\ell$")
        annotate_panel.overlay_curve(
            panel=length_panel,
            x_values=[0.01, 1.0],
            y_values=[0.01, 1.0],
            color="black",
            linestyle="-",
        )
        ratio_panel.axhline(
            y=1.0,
            color="black",
            ls="-",
        )
        ratio_panel.set_ylim((0.8, 1.1))
        ratio_panel.set_ylabel(r"measured / chosen")
        manage_figure.place_axis_labels(
            panel=ratio_panel,
            y_label_side=box_positions.Positions.Side.Right,
        )
        annotate_panel.add_custom_legend(
            panel=length_panel,
            artists=["-", *(["o"] * len(self.box_shapes))],
            labels=["measured = chosen", *[_box_shape.label for _box_shape in self.box_shapes]],
            colors=["black", *[_box_shape.color for _box_shape in self.box_shapes]],
            anchor_point_fraction=(0.0, 1.0),
            anchor_at_corner=box_positions.Positions.Corner.TopLeft,
        )
        annotate_panel.add_custom_legend(
            panel=ratio_panel,
            artists=["--"],
            labels=["expected for each box"],
            colors=["black"],
            anchor_point_fraction=(0.0, 0.0),
            anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestCorrelationLength()
    test.run()

## } V-TEST
