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
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_plots import annotate_panel, manage_figure, style_figure
from jormi.ww_types import bounds_types, box_positions

##
## === DATA TYPES
##


@dataclass(frozen=True)
class ScoredErrors:
    """True and estimated gradient errors of the scored points of one cloud, with their local resolution."""

    true_errors: NDArray[numpy.float64]
    estimated_errors: NDArray[numpy.float64]
    log10_resolutions: NDArray[numpy.float64]

    def compute_estimate_ratio(
        self,
        is_selected: NDArray[numpy.bool_],
    ) -> float:
        """RMS of the estimated error over RMS of the true error; 1 when the estimate has the right size."""
        estimated_rms = compute_rms_magnitude(self.estimated_errors[:, is_selected])
        true_rms = compute_rms_magnitude(self.true_errors[:, is_selected])
        return estimated_rms / true_rms

    def compute_missed_fraction(
        self,
        is_selected: NDArray[numpy.bool_],
    ) -> float:
        """RMS of what the estimate misses over RMS of the true error; 0 when the estimate is exact."""
        missed_rms = compute_rms_magnitude(self.true_errors[:, is_selected] - self.estimated_errors[:, is_selected])
        true_rms = compute_rms_magnitude(self.true_errors[:, is_selected])
        return missed_rms / true_rms


@dataclass(frozen=True)
class ResolutionPoint:
    log10_resolution: float
    estimate_ratio: float
    missed_fraction: float


##
## === HELPER FUNCTIONS
##


def compute_rms_magnitude(
    varray: NDArray[Any],
) -> float:
    return float(numpy.sqrt(numpy.mean(numpy.sum(varray**2, axis=0))))


def evaluate_smooth_field(
    positions: NDArray[Any],
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
    """`f = sin(x_0) + cos(2 x_1) + sin(x_2)` and its gradient; curved along every axis and periodic on `[0, 2 pi)`."""
    x0_positions, x1_positions, x2_positions = positions
    f_values = numpy.sin(x0_positions) + numpy.cos(2.0 * x1_positions) + numpy.sin(x2_positions)
    true_gradient = numpy.stack(
        [
            numpy.cos(x0_positions),
            -2.0 * numpy.sin(2.0 * x1_positions),
            numpy.cos(x2_positions),
        ],
    )
    return f_values, true_gradient


def evaluate_quadratic_field(
    positions: NDArray[Any],
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
    """A quadratic with mixed second derivatives and its gradient; the quadratic fit recovers it exactly."""
    second_derivatives = numpy.array(
        [
            [2.0, 0.5, -1.0],
            [0.5, -3.0, 0.7],
            [-1.0, 0.7, 1.5],
        ],
    )
    f_values = 0.5 * numpy.einsum("in,ij,jn->n", positions, second_derivatives, positions)
    true_gradient = second_derivatives @ positions
    return f_values, true_gradient


def sample_uneven_positions(
    *,
    random_generator: numpy.random.Generator,
    num_points: int,
    core_radius: float,
    outer_radius: float,
    density_slope: float,
) -> NDArray[numpy.float64]:
    """Points whose density is flat inside `core_radius` and falls as `r^(-density_slope)` out to `outer_radius`."""
    radius_grid = numpy.linspace(0.0, outer_radius, 4_096)
    relative_densities = numpy.minimum(1.0, (radius_grid / core_radius)**(-density_slope))
    shell_weights = relative_densities * radius_grid**2
    cumulative_weights = numpy.cumsum(shell_weights)
    cumulative_weights = cumulative_weights / cumulative_weights[-1]
    radii = numpy.interp(random_generator.uniform(size=num_points), cumulative_weights, radius_grid)
    directions = random_generator.normal(size=(3, num_points))
    directions = directions / numpy.linalg.norm(directions, axis=0)
    positions = radii * directions
    return positions


def compute_log10_resolutions(
    *,
    neighbor_search: search_neighbors.NeighborSearch,
    num_neighbors: int,
) -> NDArray[numpy.float64]:
    """`log10(n^(1/3))`, with `n` the density of the `num_neighbors` nearest points."""
    neighbor_distances, _ = neighbor_search.query_own_neighbors(num_neighbors=num_neighbors)
    enclosing_radii = neighbor_distances[:, -1]
    number_densities = num_neighbors / (4.0 / 3.0 * numpy.pi * enclosing_radii**3)
    log10_resolutions = numpy.log10(number_densities) / 3.0
    return log10_resolutions


##
## === ERROR ESTIMATE TEST
##


class TestGradientWLSErrorEstimate:
    """
    Each WLS gradient comes with an estimated error: the linear-fit gradient minus a quadratic-fit
    gradient over the same neighbours. This test asks whether that estimate can be trusted on a
    smooth field: does it have the size of the true error, and does what it misses shrink as the
    points get denser? Even clouds fill a periodic box; an uneven cloud, densest at its centre,
    is scored inside a padded cube and binned by local resolution.

    Symbols: `epsilon = grad f* - grad f` is the true error of the estimated gradient `grad f*`,
    and `delta` is its estimated error. Where the estimate is exact, `delta = epsilon`.
    """

    def __init__(
        self,
    ):
        self.seed: int = 42
        self.k_neighbors: int = 20
        ## even clouds in the periodic box `[0, 2 pi)^3`
        self.box_length: float = 2.0 * numpy.pi
        self.even_num_points_to_test: list[int] = [2_000, 8_000, 32_000, 128_000]
        ## uneven cloud, scored in `|x_i| < scored_half_width`
        self.uneven_num_points: int = 200_000
        self.core_radius: float = 0.5
        self.outer_radius: float = 8.0
        self.density_slope: float = 3.0
        self.scored_half_width: float = 3.5
        self.resolution_num_neighbors: int = 32
        self.log10_resolution_bin_edges = numpy.linspace(0.2, 1.8, 9)
        self.min_points_per_bin: int = 500
        ## panel of per-point errors: the even cloud with this many points
        self.shown_num_points: int = 32_000
        self.max_shown_points: int = 5_000
        self.even_color: str = "orangered"
        self.uneven_color: str = "#3176c6"
        ## pass criteria: the estimate has the size of the true error to within 30 percent, and
        ## what it misses shrinks with resolution, to below 30 percent at the finest even cloud
        self.estimate_ratio_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.7,
            upper=1.3,
        )
        self.max_finest_missed_fraction: float = 0.3
        self.max_quadratic_relative_mismatch: float = 1e-6

    def run(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=self.seed)
        box_bounds = bounds_types.StrictlyIncreasingBounds(lower=0.0, upper=self.box_length)
        even_points: list[ResolutionPoint] = []
        shown_even_errors: ScoredErrors | None = None
        quadratic_mismatches: list[float] = []
        for num_points in self.even_num_points_to_test:
            positions = random_generator.uniform(0.0, self.box_length, size=(3, num_points))
            neighbor_search = search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=(True, True, True),
                domain_bounds=(box_bounds, box_bounds, box_bounds),
            )
            scored_errors = self._measure_errors(
                neighbor_search=neighbor_search,
                is_scored=numpy.ones(num_points, dtype=bool),
            )
            is_all = numpy.ones(num_points, dtype=bool)
            log10_resolution = float(numpy.log10(num_points**(1.0 / 3.0) / self.box_length))
            even_point = ResolutionPoint(
                log10_resolution=log10_resolution,
                estimate_ratio=scored_errors.compute_estimate_ratio(is_all),
                missed_fraction=scored_errors.compute_missed_fraction(is_all),
            )
            even_points.append(even_point)
            if num_points == self.shown_num_points:
                shown_even_errors = scored_errors
                ## a quadratic is not periodic, so it is checked on the same points in an open box
                open_neighbor_search = search_neighbors.NeighborSearch(
                    positions=positions,
                    periodicity=(False, False, False),
                    domain_bounds=(box_bounds, box_bounds, box_bounds),
                )
                quadratic_mismatches.append(self._measure_quadratic_mismatch(neighbor_search=open_neighbor_search))
        uneven_positions = sample_uneven_positions(
            random_generator=random_generator,
            num_points=self.uneven_num_points,
            core_radius=self.core_radius,
            outer_radius=self.outer_radius,
            density_slope=self.density_slope,
        )
        outer_bounds = bounds_types.StrictlyIncreasingBounds(lower=-self.outer_radius, upper=self.outer_radius)
        uneven_neighbor_search = search_neighbors.NeighborSearch(
            positions=uneven_positions,
            periodicity=(False, False, False),
            domain_bounds=(outer_bounds, outer_bounds, outer_bounds),
        )
        is_scored = numpy.all(numpy.abs(uneven_positions) < self.scored_half_width, axis=0)
        uneven_errors = self._measure_errors(
            neighbor_search=uneven_neighbor_search,
            is_scored=is_scored,
        )
        uneven_points = self._bin_by_resolution(uneven_errors)
        quadratic_mismatches.append(self._measure_quadratic_mismatch(neighbor_search=uneven_neighbor_search))
        if shown_even_errors is None:
            raise ValueError("`shown_num_points` must be one of `even_num_points_to_test`.")
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=2,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        self._plot_point_errors(
            panel=panel_grid[0, 0],
            scored_errors=shown_even_errors,
            color=self.even_color,
            label=rf"even, $N = {self.shown_num_points}$",
        )
        self._plot_point_errors(
            panel=panel_grid[0, 1],
            scored_errors=uneven_errors,
            color=self.uneven_color,
            label=rf"uneven, $n \propto r^{{-{self.density_slope:g}}}$",
        )
        manage_figure.place_axis_labels(
            panel=panel_grid[0, 0],
            x_label_side=box_positions.Positions.Side.Top,
        )
        manage_figure.place_axis_labels(
            panel=panel_grid[0, 1],
            x_label_side=box_positions.Positions.Side.Top,
            y_label_side=box_positions.Positions.Side.Right,
        )
        self._plot_estimate_ratios(
            panel=panel_grid[1, 0],
            even_points=even_points,
            uneven_points=uneven_points,
        )
        self._plot_missed_fractions(
            panel=panel_grid[1, 1],
            even_points=even_points,
            uneven_points=uneven_points,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "gradient_wls_error_estimate.png",
        )
        self._check_results(
            even_points=even_points,
            uneven_points=uneven_points,
            quadratic_mismatches=quadratic_mismatches,
        )

    def _measure_errors(
        self,
        *,
        neighbor_search: search_neighbors.NeighborSearch,
        is_scored: NDArray[numpy.bool_],
    ) -> ScoredErrors:
        f_values, true_gradient = evaluate_smooth_field(neighbor_search.positions)
        wls_gradient = farray_operators.compute_sarray_grad(
            f_values,
            neighbor_search=neighbor_search,
            k_neighbors=self.k_neighbors,
        )
        true_errors = wls_gradient.gradient - true_gradient
        log10_resolutions = compute_log10_resolutions(
            neighbor_search=neighbor_search,
            num_neighbors=self.resolution_num_neighbors,
        )
        scored_errors = ScoredErrors(
            true_errors=true_errors[:, is_scored],
            estimated_errors=wls_gradient.estimated_error[:, is_scored],
            log10_resolutions=log10_resolutions[is_scored],
        )
        return scored_errors

    def _measure_quadratic_mismatch(
        self,
        *,
        neighbor_search: search_neighbors.NeighborSearch,
    ) -> float:
        """Largest gap between estimated and true error on a quadratic field, relative to the largest true error."""
        f_values, true_gradient = evaluate_quadratic_field(neighbor_search.positions)
        wls_gradient = farray_operators.compute_sarray_grad(
            f_values,
            neighbor_search=neighbor_search,
            k_neighbors=self.k_neighbors,
        )
        true_errors = wls_gradient.gradient - true_gradient
        mismatch = numpy.max(numpy.abs(wls_gradient.estimated_error - true_errors))
        relative_mismatch = float(mismatch / numpy.max(numpy.abs(true_errors)))
        return relative_mismatch

    def _bin_by_resolution(
        self,
        scored_errors: ScoredErrors,
    ) -> list[ResolutionPoint]:
        resolution_points: list[ResolutionPoint] = []
        bin_edges = self.log10_resolution_bin_edges
        for bin_lower, bin_upper in zip(bin_edges[:-1], bin_edges[1:]):
            is_in_bin = (scored_errors.log10_resolutions >= bin_lower) & (scored_errors.log10_resolutions < bin_upper)
            if int(numpy.sum(is_in_bin)) < self.min_points_per_bin:
                continue
            resolution_point = ResolutionPoint(
                log10_resolution=float(0.5 * (bin_lower + bin_upper)),
                estimate_ratio=scored_errors.compute_estimate_ratio(is_in_bin),
                missed_fraction=scored_errors.compute_missed_fraction(is_in_bin),
            )
            resolution_points.append(resolution_point)
        return resolution_points

    def _plot_point_errors(
        self,
        *,
        panel: manage_figure.Panel,
        scored_errors: ScoredErrors,
        color: str,
        label: str,
    ) -> None:
        """Estimated against true error per point; the points sit on the dashed line where the estimate is exact."""
        true_magnitudes = numpy.linalg.norm(scored_errors.true_errors, axis=0)
        estimated_magnitudes = numpy.linalg.norm(scored_errors.estimated_errors, axis=0)
        shown_indices = numpy.arange(min(self.max_shown_points, true_magnitudes.size))
        log10_true = numpy.log10(true_magnitudes[shown_indices])
        log10_estimated = numpy.log10(estimated_magnitudes[shown_indices])
        panel.scatter(
            x=log10_true,
            y=log10_estimated,
            c=color,
            s=2.0,
            linewidths=0.0,
        )
        lower = float(min(numpy.min(log10_true), numpy.min(log10_estimated)))
        upper = float(max(numpy.max(log10_true), numpy.max(log10_estimated)))
        annotate_panel.overlay_curve(
            panel=panel,
            x_values=numpy.array([lower, upper]),
            y_values=numpy.array([lower, upper]),
            color="black",
            linestyle="--",
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.05,
            y_pos_fraction=0.95,
            label=label,
            x_alignment=box_positions.Positions.Side.Left,
            y_alignment=box_positions.Positions.Side.Top,
        )
        panel.set_xlabel(r"$\log_{10}(|\vec{\varepsilon}|)$")
        panel.set_ylabel(r"$\log_{10}(|\vec{\delta}|)$")

    def _plot_estimate_ratios(
        self,
        *,
        panel: manage_figure.Panel,
        even_points: list[ResolutionPoint],
        uneven_points: list[ResolutionPoint],
    ) -> None:
        """RMS of the estimated error over RMS of the true error; 1 where the estimate has the right size."""
        panel.axhline(1.0, color="black", linestyle="--")
        panel.scatter(
            x=[_point.log10_resolution for _point in uneven_points],
            y=[_point.estimate_ratio for _point in uneven_points],
            c=[self.uneven_color],
            marker="s",
            edgecolors="black",
            zorder=3,
        )
        panel.scatter(
            x=[_point.log10_resolution for _point in even_points],
            y=[_point.estimate_ratio for _point in even_points],
            c=[self.even_color],
            marker="o",
            edgecolors="black",
            zorder=4,
        )
        panel.set_xlabel(r"$\log_{10}(n^{1/3})$")
        panel.set_ylabel(r"$\langle |\vec{\delta}|^2 \rangle^{1/2} / \langle |\vec{\varepsilon}|^2 \rangle^{1/2}$")
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["s", "o"],
            labels=[rf"uneven, $n \propto r^{{-{self.density_slope:g}}}$", "even"],
            colors=[self.uneven_color, self.even_color],
            anchor_point_fraction=(1.0, 0.0),
            anchor_at_corner=box_positions.Positions.Corner.BottomRight,
        )

    def _plot_missed_fractions(
        self,
        *,
        panel: manage_figure.Panel,
        even_points: list[ResolutionPoint],
        uneven_points: list[ResolutionPoint],
    ) -> None:
        """What the estimate misses, relative to the true error; it falls as the points get denser."""
        panel.scatter(
            x=[_point.log10_resolution for _point in uneven_points],
            y=[numpy.log10(_point.missed_fraction) for _point in uneven_points],
            c=[self.uneven_color],
            marker="s",
            edgecolors="black",
            zorder=3,
        )
        panel.scatter(
            x=[_point.log10_resolution for _point in even_points],
            y=[numpy.log10(_point.missed_fraction) for _point in even_points],
            c=[self.even_color],
            marker="o",
            edgecolors="black",
            zorder=4,
        )
        panel.set_xlabel(r"$\log_{10}(n^{1/3})$")
        panel.set_ylabel(
            r"$\log_{10}\big(\langle |\vec{\varepsilon} - \vec{\delta}|^2 \rangle^{1/2} / \langle |\vec{\varepsilon}|^2 \rangle^{1/2}\big)$",
        )
        manage_figure.place_axis_labels(
            panel=panel,
            y_label_side=box_positions.Positions.Side.Right,
        )

    def _check_results(
        self,
        *,
        even_points: list[ResolutionPoint],
        uneven_points: list[ResolutionPoint],
        quadratic_mismatches: list[float],
    ) -> None:
        all_points = even_points + uneven_points
        ratios_are_in_bounds = all(
            (self.estimate_ratio_bounds.lower < _point.estimate_ratio < self.estimate_ratio_bounds.upper)
            for _point in all_points
        )
        even_missed_fractions = [_point.missed_fraction for _point in even_points]
        missed_fractions_fall = all(
            (_finer < _coarser) for _coarser, _finer in zip(even_missed_fractions[:-1], even_missed_fractions[1:])
        )
        finest_missed_fraction = even_missed_fractions[-1]
        quadratic_is_exact = all(
            (_mismatch < self.max_quadratic_relative_mismatch) for _mismatch in quadratic_mismatches
        )
        summary_items = {
            "even, estimate over true error": ", ".join(f"{_point.estimate_ratio:.2f}" for _point in even_points),
            "even, fraction missed": ", ".join(f"{_point.missed_fraction:.2f}" for _point in even_points),
            "uneven, estimate over true error": ", ".join(f"{_point.estimate_ratio:.2f}" for _point in uneven_points),
            "uneven, fraction missed": ", ".join(f"{_point.missed_fraction:.2f}" for _point in uneven_points),
            "quadratic field, largest relative mismatch": ", ".join(f"{_mismatch:.1e}" for _mismatch in quadratic_mismatches),
        }
        assert ratios_are_in_bounds, f"estimated error is not the size of the true error; {summary_items}."
        assert missed_fractions_fall, f"what the estimate misses does not shrink with resolution; {summary_items}."
        assert (finest_missed_fraction < self.max_finest_missed_fraction), (
            f"the estimate misses {finest_missed_fraction:.2f} of the true error at the finest even cloud."
        )
        assert quadratic_is_exact, f"the estimate is not exact on a quadratic field; {summary_items}."
        manage_log.log_outcome(
            "Gradient WLS error estimate: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
            items=summary_items,
        )


##
## === ENTRY POINT
##


if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestGradientWLSErrorEstimate()
    test.run()

## } V-TEST
