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
from huginn import manage_log

## local
from jormi.ww_arrays import estimate_distributions
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_plots import add_color, annotate_panel, manage_figure, plot_data, style_figure
from jormi.ww_types import bounds_types, box_positions

##
## === DATA TYPES
##


@dataclass(frozen=True)
class MeasuredCloud:
    """One cloud with jumps: which stencils cross a jump, and what the WLS fit reports at each point."""

    num_points: int
    positions: NDArray[numpy.float64]
    stencil_crosses_jump: NDArray[numpy.bool_]
    unexplained_fractions: NDArray[numpy.float64]
    true_errors: NDArray[numpy.float64]
    estimated_errors: NDArray[numpy.float64]


@dataclass(frozen=True)
class FlaggedFractions:
    log10_spacing: float
    crossing_flagged: float
    clear_flagged: float


##
## === HELPER FUNCTIONS
##


def compute_jump_sides(
    positions: NDArray[Any],
) -> NDArray[numpy.float64]:
    """`+1` for `0 < x_0 < pi` and `-1` for `pi < x_0 < 2 pi`, so the field jumps by 2 at `x_0 = 0` and `x_0 = pi`."""
    jump_sides = numpy.sign(numpy.sin(positions[0]))
    return jump_sides


def evaluate_jump_field(
    positions: NDArray[Any],
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
    """A smooth periodic field plus the jumps, and the gradient of its smooth part (the jumps have none away from them)."""
    x0_positions, x1_positions, x2_positions = positions
    f_values = numpy.sin(x0_positions) + numpy.cos(2.0 * x1_positions) + numpy.sin(x2_positions)
    f_values = f_values + compute_jump_sides(positions)
    smooth_gradient = numpy.stack(
        [
            numpy.cos(x0_positions),
            -2.0 * numpy.sin(2.0 * x1_positions),
            numpy.cos(x2_positions),
        ],
    )
    return f_values, smooth_gradient


##
## === UNRESOLVED FRACTION TEST
##


class TestGradientWLSUnexplainedFraction:
    """
    The error estimate assumes the field is smooth over each stencil. The unexplained fraction
    says where it is not: the share of the weighted squared differences to the neighbours that
    a quadratic fit leaves unexplained. This test adds jumps to a smooth field and asks whether
    a single threshold on that share marks exactly the points whose neighbours span a jump, at
    every point spacing `h = (V / N)^(1/3)`. There the error estimate fails, so those points need the flag.
    """

    def __init__(
        self,
    ):
        self.seed: int = 42
        self.k_neighbors: int = 20
        self.box_length: float = 2.0 * numpy.pi
        self.num_points_to_test: list[int] = [8_000, 32_000, 128_000]
        self.unexplained_threshold: float = 0.01
        ## log10 of zero is undefined; fractions below this floor are drawn at it
        self.log10_fraction_floor: float = -8.0
        self.num_fraction_bins: int = 40
        ## data panels: the cloud with this many points, in a thin slab through the box centre
        self.shown_num_points: int = 32_000
        self.slab_half_width: float = 0.15
        self.max_shown_points: int = 5_000
        self.crossing_color: str = "orangered"
        self.clear_color: str = "#3176c6"
        ## pass criteria at every point spacing
        self.min_crossing_flagged: float = 0.99
        self.max_clear_flagged: float = 0.001

    def run(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=self.seed)
        box_bounds = bounds_types.StrictlyIncreasingBounds(lower=0.0, upper=self.box_length)
        measured_clouds: list[MeasuredCloud] = []
        for num_points in self.num_points_to_test:
            positions = random_generator.uniform(0.0, self.box_length, size=(3, num_points))
            neighbor_search = search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=(True, True, True),
                domain_bounds=(box_bounds, box_bounds, box_bounds),
            )
            measured_cloud = self._measure_cloud(neighbor_search=neighbor_search)
            measured_clouds.append(measured_cloud)
        flagged_fractions = [self._count_flagged(_cloud) for _cloud in measured_clouds]
        shown_clouds = [_cloud for _cloud in measured_clouds if _cloud.num_points == self.shown_num_points]
        if len(shown_clouds) != 1:
            raise ValueError("`shown_num_points` must be one of `num_points_to_test`.")
        shown_cloud = shown_clouds[0]
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=2,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        self._plot_slab(
            panel=panel_grid[0, 0],
            measured_cloud=shown_cloud,
        )
        self._plot_fraction_pdfs(
            panel=panel_grid[0, 1],
            measured_cloud=shown_cloud,
        )
        self._plot_flagged_fractions(
            panel=panel_grid[1, 0],
            flagged_fractions=flagged_fractions,
        )
        self._plot_point_errors(
            panel=panel_grid[1, 1],
            measured_cloud=shown_cloud,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "gradient_wls_unexplained_fraction.png",
        )
        self._check_results(flagged_fractions=flagged_fractions)

    def _measure_cloud(
        self,
        *,
        neighbor_search: search_neighbors.NeighborSearch,
    ) -> MeasuredCloud:
        f_values, smooth_gradient = evaluate_jump_field(neighbor_search.positions)
        wls_gradient = farray_operators.compute_sarray_grad(
            f_values,
            neighbor_search=neighbor_search,
            k_neighbors=self.k_neighbors,
        )
        _, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=self.k_neighbors)
        jump_sides = compute_jump_sides(neighbor_search.positions)
        stencil_crosses_jump = numpy.any(jump_sides[neighbor_indices] != jump_sides[:, numpy.newaxis], axis=1)
        measured_cloud = MeasuredCloud(
            num_points=neighbor_search.num_points,
            positions=numpy.asarray(neighbor_search.positions, dtype=numpy.float64),
            stencil_crosses_jump=stencil_crosses_jump,
            unexplained_fractions=wls_gradient.unexplained_fraction,
            true_errors=wls_gradient.gradient - smooth_gradient,
            estimated_errors=wls_gradient.estimated_error,
        )
        return measured_cloud

    def _count_flagged(
        self,
        measured_cloud: MeasuredCloud,
    ) -> FlaggedFractions:
        is_flagged = (measured_cloud.unexplained_fractions > self.unexplained_threshold)
        crosses = measured_cloud.stencil_crosses_jump
        flagged_fractions = FlaggedFractions(
            log10_spacing=float(numpy.log10(self.box_length / measured_cloud.num_points**(1.0 / 3.0))),
            crossing_flagged=float(numpy.mean(is_flagged[crosses])),
            clear_flagged=float(numpy.mean(is_flagged[~crosses])),
        )
        return flagged_fractions

    def _compute_log10_fractions(
        self,
        unexplained_fractions: NDArray[Any],
    ) -> NDArray[numpy.float64]:
        floored_fractions = numpy.maximum(unexplained_fractions, 10.0**self.log10_fraction_floor)
        log10_fractions = numpy.log10(floored_fractions)
        return log10_fractions

    def _plot_slab(
        self,
        *,
        panel: manage_figure.Panel,
        measured_cloud: MeasuredCloud,
    ) -> None:
        """Unexplained fraction in a thin slab; the jumps run along `x_0 = 0` and `x_0 = pi`."""
        x0_positions, x1_positions, x2_positions = measured_cloud.positions
        is_in_slab = (numpy.abs(x2_positions - 0.5 * self.box_length) < self.slab_half_width)
        log10_fractions = self._compute_log10_fractions(measured_cloud.unexplained_fractions[is_in_slab])
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(palette_name="cmr.arctic"),
            value_bounds=bounds_types.StrictlyIncreasingBounds(lower=-6.0, upper=0.0),
        )
        panel.scatter(
            x=x0_positions[is_in_slab],
            y=x1_positions[is_in_slab],
            c=log10_fractions,
            cmap=palette.mpl_cmap,
            norm=palette.mpl_norm,
            s=4.0,
            linewidths=0.0,
        )
        add_color.add_inset_colorbar(
            panel=panel,
            palette=palette,
            label=r"$\log_{10}(\mathrm{unexplained\ fraction})$",
            colorbar_corner=box_positions.Positions.Corner.BottomLeft,
            colorbar_length_fraction=0.75,
            box_alpha=0.8,
        )
        panel.set_xlim((0.0, self.box_length))
        panel.set_ylim((0.0, self.box_length))
        panel.set_xlabel(r"$x_0$")
        panel.set_ylabel(r"$x_1$")
        manage_figure.place_axis_labels(
            panel=panel,
            x_label_side=box_positions.Positions.Side.Top,
        )

    def _plot_fraction_pdfs(
        self,
        *,
        panel: manage_figure.Panel,
        measured_cloud: MeasuredCloud,
    ) -> None:
        """Distribution of the unexplained fraction for points whose stencil spans a jump and for the rest."""
        crosses = measured_cloud.stencil_crosses_jump
        for is_selected, color in [(crosses, self.crossing_color), (~crosses, self.clear_color)]:
            log10_fractions = self._compute_log10_fractions(measured_cloud.unexplained_fractions[is_selected])
            estimated_pdf = estimate_distributions.estimate_pdf(
                values=log10_fractions,
                num_bins=self.num_fraction_bins,
            )
            plot_data.plot_pdf(
                panel=panel,
                estimated_pdf=estimated_pdf,
                color=color,
            )
        panel.axvline(numpy.log10(self.unexplained_threshold), color="black", linestyle="--")
        panel.set_xlabel(r"$\log_{10}(\mathrm{unexplained\ fraction})$")
        panel.set_ylabel(r"$\log_{10}\big(p[\log_{10}(\mathrm{unexplained\ fraction})]\big)$")
        manage_figure.place_axis_labels(
            panel=panel,
            x_label_side=box_positions.Positions.Side.Top,
            y_label_side=box_positions.Positions.Side.Right,
        )

    def _plot_flagged_fractions(
        self,
        *,
        panel: manage_figure.Panel,
        flagged_fractions: list[FlaggedFractions],
    ) -> None:
        """Share of each group above the threshold: all of the points that span a jump, none of the rest."""
        log10_spacings = [_fractions.log10_spacing for _fractions in flagged_fractions]
        panel.scatter(
            x=log10_spacings,
            y=[_fractions.crossing_flagged for _fractions in flagged_fractions],
            c=[self.crossing_color],
            marker="o",
            edgecolors="black",
        )
        panel.scatter(
            x=log10_spacings,
            y=[_fractions.clear_flagged for _fractions in flagged_fractions],
            c=[self.clear_color],
            marker="s",
            edgecolors="black",
        )
        panel.set_ylim((-0.05, 1.05))
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o", "s"],
            labels=["stencil spans a jump", "stencil clear of jumps"],
            colors=[self.crossing_color, self.clear_color],
            anchor_point_fraction=(0.05, 0.5),
            anchor_at_corner=box_positions.Positions.Edge.Left,
        )
        panel.set_xlabel(r"$\log_{10}(h)$")
        panel.set_ylabel(rf"share above ${self.unexplained_threshold:g}$")

    def _plot_point_errors(
        self,
        *,
        panel: manage_figure.Panel,
        measured_cloud: MeasuredCloud,
    ) -> None:
        """Estimated against true error per point: on the dashed line away from the jumps, off it across them."""
        crosses = measured_cloud.stencil_crosses_jump
        log10_bounds: list[float] = []
        for is_selected, color in [(~crosses, self.clear_color), (crosses, self.crossing_color)]:
            selected_indices = numpy.flatnonzero(is_selected)[:self.max_shown_points]
            log10_true = numpy.log10(numpy.linalg.norm(measured_cloud.true_errors[:, selected_indices], axis=0))
            log10_estimated = numpy.log10(numpy.linalg.norm(measured_cloud.estimated_errors[:, selected_indices], axis=0))
            panel.scatter(
                x=log10_true,
                y=log10_estimated,
                c=color,
                s=2.0,
                linewidths=0.0,
            )
            log10_bounds.extend([float(numpy.min(log10_true)), float(numpy.max(log10_true))])
        line_values = numpy.array([min(log10_bounds), max(log10_bounds)])
        annotate_panel.overlay_curve(
            panel=panel,
            x_values=line_values,
            y_values=line_values,
            color="black",
            linestyle="--",
        )
        panel.set_xlabel(r"$\log_{10}(|\vec{\varepsilon}|)$")
        panel.set_ylabel(r"$\log_{10}(|\vec{\delta}|)$")
        manage_figure.place_axis_labels(
            panel=panel,
            y_label_side=box_positions.Positions.Side.Right,
        )

    def _check_results(
        self,
        *,
        flagged_fractions: list[FlaggedFractions],
    ) -> None:
        summary_items = {
            "stencils spanning a jump, share flagged": ", ".join(
                f"{_fractions.crossing_flagged:.3f}" for _fractions in flagged_fractions
            ),
            "stencils clear of jumps, share flagged": ", ".join(
                f"{_fractions.clear_flagged:.4f}" for _fractions in flagged_fractions
            ),
        }
        crossing_are_flagged = all(
            (_fractions.crossing_flagged >= self.min_crossing_flagged) for _fractions in flagged_fractions
        )
        clear_are_not_flagged = all(
            (_fractions.clear_flagged <= self.max_clear_flagged) for _fractions in flagged_fractions
        )
        assert crossing_are_flagged, f"points whose stencil spans a jump are missed; {summary_items}."
        assert clear_are_not_flagged, f"points clear of jumps are flagged; {summary_items}."
        manage_log.log_outcome(
            "Gradient WLS unexplained fraction: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
            items=summary_items,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestGradientWLSUnexplainedFraction()
    test.run()

## } V-TEST
