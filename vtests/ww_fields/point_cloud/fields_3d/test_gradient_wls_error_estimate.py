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
    plot_data,
    style_figure,
)

## local
from jormi.ww_arrays import estimate_distributions
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators

##
## === DATA TYPES
##


@dataclass(frozen=True)
class PointErrors:
    """True and estimated gradient errors at the checked points of one cloud, with the local resolution of each."""

    true_errors: NDArray[numpy.float64]
    estimated_errors: NDArray[numpy.float64]
    log10_resolutions: NDArray[numpy.float64]

    def compute_estimate_ratio(
        self,
        is_selected: NDArray[numpy.bool_],
    ) -> float:
        """Compute the RMS estimated error over the RMS true error; 1 when the estimate has the right size."""
        estimated_rms = compute_rms_magnitude(self.estimated_errors[:, is_selected])
        true_rms = compute_rms_magnitude(self.true_errors[:, is_selected])
        return estimated_rms / true_rms

    def compute_missed_fraction(
        self,
        is_selected: NDArray[numpy.bool_],
    ) -> float:
        """Compute the RMS of the true minus the estimated error over the RMS true error; 0 when the estimate is exact."""
        missed_rms = compute_rms_magnitude(
            self.true_errors[:, is_selected] - self.estimated_errors[:, is_selected],
        )
        true_rms = compute_rms_magnitude(self.true_errors[:, is_selected])
        return missed_rms / true_rms


@dataclass(frozen=True)
class ResolutionPoint:
    log10_resolution: float
    estimate_ratio: float
    missed_fraction: float


@dataclass(frozen=True)
class JumpCloud:
    """A cloud sampling a field with jumps: which stencils cross a jump, and the unexplained fraction at each point."""

    num_points: int
    positions: NDArray[numpy.float64]
    stencil_crosses_jump: NDArray[numpy.bool_]
    unexplained_fractions: NDArray[numpy.float64]
    cell_is_unexplained: NDArray[numpy.bool_]


@dataclass(frozen=True)
class FlaggedFractions:
    """Share of points flagged by `find_unexplained_cells`, among stencils that cross a jump and among the rest."""

    num_points: int
    crossing_flagged: float
    one_sided_flagged: float


##
## === HELPER FUNCTIONS
##


def compute_rms_magnitude(
    varray: NDArray[Any],
) -> float:
    squared_magnitudes = numpy.sum(
        varray**2,
        axis=0,
    )
    return float(numpy.sqrt(numpy.mean(squared_magnitudes)))


def evaluate_smooth_field(
    positions: NDArray[Any],
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
    """Evaluate `f = sin(x_0) + cos(2 x_1) + sin(x_2)` and its gradient; periodic on `[0, 2 pi)`."""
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
    """Evaluate `f = x_i H_ij x_j / 2` and its gradient `H_ij x_j`, for a fixed `H_ij` with mixed terms."""
    second_derivatives = numpy.array([
        [2.0, 0.5, -1.0],
        [0.5, -3.0, 0.7],
        [-1.0, 0.7, 1.5],
    ])
    f_values = 0.5 * numpy.einsum("in,ij,jn->n", positions, second_derivatives, positions)
    true_gradient = second_derivatives @ positions
    return f_values, true_gradient


def compute_jump_sides(
    positions: NDArray[Any],
) -> NDArray[numpy.float64]:
    """Return `sign(sin(x_0))`: a step of 2 at `x_0 = 0` and `x_0 = pi`."""
    jump_sides = numpy.sign(numpy.sin(positions[0]))
    return jump_sides


def sample_uneven_positions(
    *,
    random_generator: numpy.random.Generator,
    num_points: int,
    core_radius: float,
    outer_radius: float,
    density_slope: float,
) -> NDArray[numpy.float64]:
    """Sample points whose number density is flat inside `core_radius` and falls as `r^(-density_slope)` out to `outer_radius`."""
    radius_grid = numpy.linspace(
        start=0.0,
        stop=outer_radius,
        num=4_096,
    )
    relative_densities = (numpy.maximum(radius_grid, core_radius) / core_radius)**(-density_slope)
    shell_counts = relative_densities * radius_grid**2
    cumulative_counts = numpy.cumsum(shell_counts)
    cumulative_fraction = cumulative_counts / cumulative_counts[-1]
    uniform_draws = random_generator.uniform(
        low=0.0,
        high=1.0,
        size=num_points,
    )
    radii = numpy.interp(
        x=uniform_draws,
        xp=cumulative_fraction,
        fp=radius_grid,
    )
    directions = random_generator.normal(size=(3, num_points))
    direction_lengths = numpy.linalg.norm(
        directions,
        axis=0,
    )
    positions = radii * directions / direction_lengths
    return positions


def make_box_search(
    *,
    positions: NDArray[Any],
    box_length: float,
    is_periodic: bool,
) -> search_neighbors.NeighborSearch:
    box_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=box_length,
    )
    return search_neighbors.NeighborSearch(
        positions=positions,
        periodicity=(is_periodic, is_periodic, is_periodic),
        domain_bounds=(box_bounds, box_bounds, box_bounds),
    )


def compute_log10_fractions(
    *,
    unexplained_fractions: NDArray[Any],
    log10_fraction_floor: float,
) -> NDArray[numpy.float64]:
    """Compute `log10` of the unexplained fractions, with a fraction of 0 drawn at `log10_fraction_floor`."""
    floored_fractions = numpy.maximum(
        unexplained_fractions,
        10.0**log10_fraction_floor,
    )
    return numpy.log10(floored_fractions)


##
## === ERROR ESTIMATE TEST
##


class TestGradientWLSErrorEstimate:
    """
    Check that the estimated error of the WLS gradient matches its true error on smooth fields, and that the unexplained fraction flags the stencils where it cannot.

    The fields have exact gradients, so the true error, the WLS gradient minus the true gradient, can be measured. On a smooth field, the estimated error should match the true error and miss less as the resolution grows, on even clouds and on an uneven one; on a quadratic it should be exact. The local resolution is one over the local spacing between points (see `NeighborSearch.compute_local_spacings`). On a field with jumps, `find_unexplained_cells` should flag every point with neighbours across a jump and none of the others.
    """

    def __init__(
        self,
    ):
        self.seed: int = 42
        self.k_neighbors: int = 20
        ## even clouds fill the periodic box `[0, 2 pi)^3`; every point is checked
        self.box_length: float = 2.0 * numpy.pi
        self.even_num_points_to_test: list[int] = [2_000, 8_000, 32_000, 128_000]
        ## the uneven cloud extends to `outer_radius`; only points in the inner cube `|x_0|, |x_1|, |x_2| < inner_half_width` are checked
        self.uneven_num_points: int = 200_000
        self.core_radius: float = 0.5
        self.outer_radius: float = 8.0
        self.density_slope: float = 3.0
        self.inner_half_width: float = 3.5
        self.resolution_num_neighbors: int = 32
        self.log10_resolution_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.2,
            upper=1.8,
        )
        self.num_resolution_bins: int = 8
        self.min_points_per_bin: int = 500
        ## clouds sampling the field with jumps
        self.jump_num_points_to_test: list[int] = [8_000, 32_000, 128_000]
        ## `log10(0)` is undefined, so an unexplained fraction of 0 is drawn at this floor
        self.log10_fraction_floor: float = -8.0
        self.num_fraction_bins: int = 40
        ## data panels: the clouds with this many points; the jump cloud in a thin slice through the box centre
        self.shown_num_points: int = 32_000
        self.max_shown_points: int = 5_000
        self.slice_half_width: float = 0.15
        self.even_color: str = "orangered"
        self.uneven_color: str = "#3176c6"
        self.crossing_color: str = "orangered"
        self.one_sided_color: str = "#3176c6"
        ## pass criteria
        self.estimate_ratio_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.7,
            upper=1.3,
        )
        self.max_finest_missed_fraction: float = 0.3
        self.max_quadratic_relative_mismatch: float = 1e-6
        self.min_crossing_flagged: float = 0.99
        self.max_one_sided_flagged: float = 0.001

    def run(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=self.seed)
        ## smooth field on even clouds; a quadratic on the shown cloud, in an open box since a quadratic is not periodic
        even_points: list[ResolutionPoint] = []
        shown_even_errors: PointErrors | None = None
        quadratic_mismatches: list[float] = []
        for num_points in self.even_num_points_to_test:
            positions = random_generator.uniform(
                low=0.0,
                high=self.box_length,
                size=(3, num_points),
            )
            is_checked = numpy.ones(
                shape=num_points,
                dtype=bool,
            )
            point_errors = self._measure_errors(
                neighbor_search=make_box_search(
                    positions=positions,
                    box_length=self.box_length,
                    is_periodic=True,
                ),
                is_checked=is_checked,
            )
            even_point = ResolutionPoint(
                log10_resolution=float(numpy.log10(num_points**(1.0 / 3.0) / self.box_length)),
                estimate_ratio=point_errors.compute_estimate_ratio(is_checked),
                missed_fraction=point_errors.compute_missed_fraction(is_checked),
            )
            even_points.append(even_point)
            if num_points == self.shown_num_points:
                shown_even_errors = point_errors
                quadratic_mismatch = self._measure_quadratic_mismatch(
                    neighbor_search=make_box_search(
                        positions=positions,
                        box_length=self.box_length,
                        is_periodic=False,
                    ),
                )
                quadratic_mismatches.append(quadratic_mismatch)
        if shown_even_errors is None:
            raise ValueError("`shown_num_points` must be one of `even_num_points_to_test`.")
        ## smooth field and the quadratic on the uneven cloud
        uneven_positions = sample_uneven_positions(
            random_generator=random_generator,
            num_points=self.uneven_num_points,
            core_radius=self.core_radius,
            outer_radius=self.outer_radius,
            density_slope=self.density_slope,
        )
        outer_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-self.outer_radius,
            upper=self.outer_radius,
        )
        uneven_neighbor_search = search_neighbors.NeighborSearch(
            positions=uneven_positions,
            periodicity=(False, False, False),
            domain_bounds=(outer_bounds, outer_bounds, outer_bounds),
        )
        is_inner = numpy.all(
            numpy.abs(uneven_positions) < self.inner_half_width,
            axis=0,
        )
        uneven_errors = self._measure_errors(
            neighbor_search=uneven_neighbor_search,
            is_checked=is_inner,
        )
        uneven_points = self._bin_by_resolution(uneven_errors)
        quadratic_mismatches.append(self._measure_quadratic_mismatch(neighbor_search=uneven_neighbor_search))
        ## field with jumps
        jump_clouds: list[JumpCloud] = []
        for num_points in self.jump_num_points_to_test:
            positions = random_generator.uniform(
                low=0.0,
                high=self.box_length,
                size=(3, num_points),
            )
            jump_cloud = self._measure_jump_cloud(
                neighbor_search=make_box_search(
                    positions=positions,
                    box_length=self.box_length,
                    is_periodic=True,
                ),
            )
            jump_clouds.append(jump_cloud)
        flagged_fractions = [self._count_flagged(_jump_cloud) for _jump_cloud in jump_clouds]
        shown_jump_clouds = [
            _jump_cloud for _jump_cloud in jump_clouds if _jump_cloud.num_points == self.shown_num_points
        ]
        num_shown_jump_clouds = len(shown_jump_clouds)
        if num_shown_jump_clouds != 1:
            raise ValueError("`shown_num_points` must be one of `jump_num_points_to_test`.")
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=3,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
            ## room for the middle row x-axis label
            panel_row_gap_pt=45.0,
        )
        self._plot_point_errors(
            panel=panel_grid[0, 0],
            point_errors=shown_even_errors,
            color=self.even_color,
            label=rf"even, $N = {self.shown_num_points}$",
            symbols_are_named=True,
        )
        self._plot_point_errors(
            panel=panel_grid[0, 1],
            point_errors=uneven_errors,
            color=self.uneven_color,
            label=rf"uneven, $n \propto r^{{-{self.density_slope:g}}}$",
            symbols_are_named=False,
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
        self._plot_jump_slice(
            panel=panel_grid[2, 0],
            jump_cloud=shown_jump_clouds[0],
        )
        self._plot_fraction_pdfs(
            panel=panel_grid[2, 1],
            jump_cloud=shown_jump_clouds[0],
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
        for panel in panel_grid[1:, 1]:
            manage_figure.place_axis_labels(
                panel=panel,
                y_label_side=box_positions.Positions.Side.Right,
            )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "gradient_wls_error_estimate.png",
        )
        self._check_results(
            even_points=even_points,
            uneven_points=uneven_points,
            quadratic_mismatches=quadratic_mismatches,
            flagged_fractions=flagged_fractions,
        )

    def _measure_errors(
        self,
        *,
        neighbor_search: search_neighbors.NeighborSearch,
        is_checked: NDArray[numpy.bool_],
    ) -> PointErrors:
        f_values, true_gradient = evaluate_smooth_field(neighbor_search.positions)
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            f_values,
            neighbor_search=neighbor_search,
            k_neighbors=self.k_neighbors,
        )
        local_spacings = neighbor_search.compute_local_spacings(num_neighbors=self.resolution_num_neighbors)
        true_errors = wls_gradient_farrays.grad_farray - true_gradient
        point_errors = PointErrors(
            true_errors=true_errors[:, is_checked],
            estimated_errors=wls_gradient_farrays.estimated_error_farray[:, is_checked],
            log10_resolutions=-numpy.log10(local_spacings[is_checked]),
        )
        return point_errors

    def _measure_quadratic_mismatch(
        self,
        *,
        neighbor_search: search_neighbors.NeighborSearch,
    ) -> float:
        """Compute the largest miss of the estimated error over the largest true error, on the quadratic field."""
        f_values, true_gradient = evaluate_quadratic_field(neighbor_search.positions)
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            f_values,
            neighbor_search=neighbor_search,
            k_neighbors=self.k_neighbors,
        )
        true_errors = wls_gradient_farrays.grad_farray - true_gradient
        max_mismatch = numpy.max(numpy.abs(wls_gradient_farrays.estimated_error_farray - true_errors))
        max_true_error = numpy.max(numpy.abs(true_errors))
        return float(max_mismatch / max_true_error)

    def _measure_jump_cloud(
        self,
        *,
        neighbor_search: search_neighbors.NeighborSearch,
    ) -> JumpCloud:
        """Fit the smooth field plus `sign(sin(x_0))`; a stencil crosses a jump when one of its neighbours sits on the other side."""
        smooth_values, _ = evaluate_smooth_field(neighbor_search.positions)
        jump_sides = compute_jump_sides(neighbor_search.positions)
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            smooth_values + jump_sides,
            neighbor_search=neighbor_search,
            k_neighbors=self.k_neighbors,
        )
        _, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=self.k_neighbors)
        neighbor_is_across = (jump_sides[neighbor_indices] != jump_sides[:, numpy.newaxis])
        stencil_crosses_jump = numpy.any(
            neighbor_is_across,
            axis=1,
        )
        jump_cloud = JumpCloud(
            num_points=neighbor_search.num_points,
            positions=numpy.asarray(neighbor_search.positions, dtype=numpy.float64),
            stencil_crosses_jump=stencil_crosses_jump,
            unexplained_fractions=wls_gradient_farrays.unexplained_fraction_farray,
            cell_is_unexplained=farray_operators.find_unexplained_cells(wls_gradient_farrays),
        )
        return jump_cloud

    def _count_flagged(
        self,
        jump_cloud: JumpCloud,
    ) -> FlaggedFractions:
        crosses_jump = jump_cloud.stencil_crosses_jump
        cell_is_unexplained = jump_cloud.cell_is_unexplained
        flagged_fractions = FlaggedFractions(
            num_points=jump_cloud.num_points,
            crossing_flagged=float(numpy.mean(cell_is_unexplained[crosses_jump])),
            one_sided_flagged=float(numpy.mean(cell_is_unexplained[~crosses_jump])),
        )
        return flagged_fractions

    def _bin_by_resolution(
        self,
        point_errors: PointErrors,
    ) -> list[ResolutionPoint]:
        bin_edges = numpy.linspace(
            start=self.log10_resolution_bounds.lower,
            stop=self.log10_resolution_bounds.upper,
            num=self.num_resolution_bins + 1,
        )
        resolution_points: list[ResolutionPoint] = []
        for bin_lower, bin_upper in zip(bin_edges[:-1], bin_edges[1:]):
            is_in_bin = (point_errors.log10_resolutions
                         >= bin_lower) & (point_errors.log10_resolutions < bin_upper)
            num_points_in_bin = int(numpy.count_nonzero(is_in_bin))
            if num_points_in_bin < self.min_points_per_bin:
                continue
            resolution_point = ResolutionPoint(
                log10_resolution=float(0.5 * (bin_lower + bin_upper)),
                estimate_ratio=point_errors.compute_estimate_ratio(is_in_bin),
                missed_fraction=point_errors.compute_missed_fraction(is_in_bin),
            )
            resolution_points.append(resolution_point)
        return resolution_points

    def _plot_point_errors(
        self,
        *,
        panel: manage_figure.Panel,
        point_errors: PointErrors,
        color: str,
        label: str,
        symbols_are_named: bool,
    ) -> None:
        """Plot the estimated against the true error size at each point; on the dashed line the estimate is exact."""
        num_shown_points = min(self.max_shown_points, point_errors.true_errors.shape[1])
        log10_true = numpy.log10(
            numpy.linalg.norm(
                point_errors.true_errors[:, :num_shown_points],
                axis=0,
            ),
        )
        log10_estimated = numpy.log10(
            numpy.linalg.norm(
                point_errors.estimated_errors[:, :num_shown_points],
                axis=0,
            ),
        )
        panel.scatter(
            x=log10_true,
            y=log10_estimated,
            c=color,
            s=2.0,
            linewidths=0.0,
        )
        line_lower = float(
            min(
                numpy.min(log10_true),
                numpy.min(log10_estimated),
            ),
        )
        line_upper = float(
            max(
                numpy.max(log10_true),
                numpy.max(log10_estimated),
            ),
        )
        annotate_panel.overlay_curve(
            panel=panel,
            x_values=numpy.array([line_lower, line_upper]),
            y_values=numpy.array([line_lower, line_upper]),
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
        if symbols_are_named:
            x_label = r"$\log_{10}(|\vec{\varepsilon}|)$, with $\vec{\varepsilon} \equiv \nabla f^* - \nabla f$"
            y_label = r"$\log_{10}(|\vec{\varepsilon}^*|)$, with $\vec{\varepsilon}^* \equiv \nabla f^* - \nabla f^*_\text{quadratic}$"
        else:
            x_label = r"$\log_{10}(|\vec{\varepsilon}|)$"
            y_label = r"$\log_{10}(|\vec{\varepsilon}^*|)$"
        panel.set_xlabel(x_label)
        panel.set_ylabel(y_label)

    def _plot_estimate_ratios(
        self,
        *,
        panel: manage_figure.Panel,
        even_points: list[ResolutionPoint],
        uneven_points: list[ResolutionPoint],
    ) -> None:
        panel.axhline(
            y=1.0,
            color="black",
            linestyle="--",
        )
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
        panel.set_xlabel(r"$\log_{10}(1 / \Delta x)$")
        panel.set_ylabel(
            r"$\langle |\vec{\varepsilon}^*|^2 \rangle_i^{1/2} / \langle |\vec{\varepsilon}|^2 \rangle_i^{1/2}$",
        )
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
        panel.set_xlabel(r"$\log_{10}(1 / \Delta x)$")
        panel.set_ylabel(
            r"$\log_{10}\big(\langle |\vec{\varepsilon} - \vec{\varepsilon}^*|^2 \rangle_i^{1/2} / \langle |\vec{\varepsilon}|^2 \rangle_i^{1/2}\big)$",
        )

    def _plot_jump_slice(
        self,
        *,
        panel: manage_figure.Panel,
        jump_cloud: JumpCloud,
    ) -> None:
        """Plot the unexplained fraction in a thin slice through the box centre; the jumps run along `x_0 = 0` and `x_0 = pi`."""
        x0_positions, x1_positions, x2_positions = jump_cloud.positions
        is_in_slice = (numpy.abs(x2_positions - 0.5 * self.box_length) < self.slice_half_width)
        log10_fractions = compute_log10_fractions(
            unexplained_fractions=jump_cloud.unexplained_fractions[is_in_slice],
            log10_fraction_floor=self.log10_fraction_floor,
        )
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(palette_name="cmr.arctic"),
            value_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=-6.0,
                upper=0.0,
            ),
        )
        panel.scatter(
            x=x0_positions[is_in_slice],
            y=x1_positions[is_in_slice],
            c=log10_fractions,
            cmap=palette.mpl_cmap,
            norm=palette.mpl_norm,
            s=4.0,
            linewidths=0.0,
        )
        add_color.add_inset_colorbar(
            panel=panel,
            palette=palette,
            label=r"$\log_{10}(\text{unexplained} / \text{total variation})$",
            colorbar_corner=box_positions.Positions.Corner.BottomLeft,
            colorbar_length_fraction=0.75,
            box_alpha=0.8,
        )
        panel.set_xlim((0.0, self.box_length))
        panel.set_ylim((0.0, self.box_length))
        panel.set_xlabel(r"$x_0$")
        panel.set_ylabel(r"$x_1$")

    def _plot_fraction_pdfs(
        self,
        *,
        panel: manage_figure.Panel,
        jump_cloud: JumpCloud,
    ) -> None:
        """Plot the PDF of the unexplained fraction for stencils that cross a jump and for the rest, with the default threshold dashed."""
        crosses_jump = jump_cloud.stencil_crosses_jump
        for is_selected, color in [
            (crosses_jump, self.crossing_color),
            (~crosses_jump, self.one_sided_color),
        ]:
            log10_fractions = compute_log10_fractions(
                unexplained_fractions=jump_cloud.unexplained_fractions[is_selected],
                log10_fraction_floor=self.log10_fraction_floor,
            )
            estimated_pdf = estimate_distributions.estimate_pdf(
                values=log10_fractions,
                num_bins=self.num_fraction_bins,
            )
            plot_data.plot_pdf(
                panel=panel,
                bin_edges=estimated_pdf.bins.bin_edges,
                densities=estimated_pdf.densities,
                color=color,
            )
        ## headroom for the legend, which the threshold line stops below
        lower_density, upper_density = panel.get_ylim()
        legend_headroom = 1.5
        panel.set_ylim((lower_density, upper_density + legend_headroom))
        line_top_fraction = (upper_density -
                             lower_density) / (upper_density + legend_headroom - lower_density)
        panel.axvline(
            x=numpy.log10(farray_operators.DEFAULT_MAX_UNEXPLAINED_FRACTION),
            ymax=line_top_fraction,
            color="black",
            linestyle="--",
        )
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["-", "-"],
            labels=["neighbours across a jump", "neighbours on one side"],
            colors=[self.crossing_color, self.one_sided_color],
            anchor_point_fraction=(0.0, 1.0),
            anchor_at_corner=box_positions.Positions.Corner.TopLeft,
        )
        panel.set_xlabel(r"$\log_{10}(\text{unexplained} / \text{total variation})$")
        panel.set_ylabel(r"$\log_{10}\big[p(\cdot)\big]$")

    def _check_results(
        self,
        *,
        even_points: list[ResolutionPoint],
        uneven_points: list[ResolutionPoint],
        quadratic_mismatches: list[float],
        flagged_fractions: list[FlaggedFractions],
    ) -> None:
        all_points = even_points + uneven_points
        ratios_are_in_bounds = all(
            (self.estimate_ratio_bounds.lower < _point.estimate_ratio < self.estimate_ratio_bounds.upper)
            for _point in all_points
        )
        even_missed_fractions = [_point.missed_fraction for _point in even_points]
        missed_fractions_fall = all(
            (_finer < _coarser)
            for _coarser, _finer in zip(even_missed_fractions[:-1], even_missed_fractions[1:])
        )
        finest_missed_fraction = even_missed_fractions[-1]
        finest_miss_is_small = (finest_missed_fraction < self.max_finest_missed_fraction)
        quadratic_is_exact = all(
            (_mismatch < self.max_quadratic_relative_mismatch) for _mismatch in quadratic_mismatches
        )
        crossing_are_flagged = all(
            (_fractions.crossing_flagged >= self.min_crossing_flagged) for _fractions in flagged_fractions
        )
        one_sided_are_not_flagged = all(
            (_fractions.one_sided_flagged <= self.max_one_sided_flagged) for _fractions in flagged_fractions
        )
        summary_items = {
            "even, estimate over true error":
            ", ".join(f"{_point.estimate_ratio:.2f}" for _point in even_points),
            "even, fraction missed":
            ", ".join(f"{_point.missed_fraction:.2f}" for _point in even_points),
            "uneven, estimate over true error":
            ", ".join(f"{_point.estimate_ratio:.2f}" for _point in uneven_points),
            "uneven, fraction missed":
            ", ".join(f"{_point.missed_fraction:.2f}" for _point in uneven_points),
            "quadratic field, largest relative mismatch":
            ", ".join(f"{_mismatch:.1e}" for _mismatch in quadratic_mismatches),
            "jumps, neighbours across a jump, share flagged":
            ", ".join(f"{_fractions.crossing_flagged:.3f}" for _fractions in flagged_fractions),
            "jumps, neighbours on one side, share flagged":
            ", ".join(f"{_fractions.one_sided_flagged:.4f}" for _fractions in flagged_fractions),
        }
        assert ratios_are_in_bounds, f"estimated error is not the size of the true error; {summary_items}."
        assert missed_fractions_fall, f"what the estimate misses does not shrink with resolution; {summary_items}."
        assert finest_miss_is_small, f"the estimate misses {finest_missed_fraction:.2f} of the true error at the finest even cloud."
        assert quadratic_is_exact, f"the estimate is not exact on a quadratic field; {summary_items}."
        assert crossing_are_flagged, f"points with neighbours across a jump are missed; {summary_items}."
        assert one_sided_are_not_flagged, f"points with neighbours on one side are flagged; {summary_items}."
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
