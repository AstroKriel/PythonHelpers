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
    annotate_panel,
    box_positions,
    manage_figure,
    style_figure,
)

## local
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_data import fit_series, series_types

##
## === DATA TYPES
##


@dataclass(frozen=True)
class WavePoint:
    """Mean unexplained fraction and relative gradient errors over points that sample a wave at one number of points per wavelength."""

    log10_points_per_wavelength: float
    mean_fraction: float
    true_relative_error: float
    estimated_relative_error: float


@dataclass(frozen=True)
class WaveSample:
    """One wave fitted on one cloud: per point, the points per wavelength, unexplained fraction, true and estimated errors, and true gradient."""

    log10_points_per_wavelength: NDArray[numpy.float64]
    unexplained_fractions: NDArray[numpy.float64]
    true_errors: NDArray[numpy.float64]
    estimated_errors: NDArray[numpy.float64]
    true_gradients: NDArray[numpy.float64]

    def summarise(
        self,
        is_selected: NDArray[numpy.bool_],
    ) -> WavePoint:
        gradient_rms = compute_rms_magnitude(self.true_gradients[:, is_selected])
        wave_point = WavePoint(
            log10_points_per_wavelength=float(numpy.mean(self.log10_points_per_wavelength[is_selected])),
            mean_fraction=float(numpy.mean(self.unexplained_fractions[is_selected])),
            true_relative_error=compute_rms_magnitude(self.true_errors[:, is_selected]) / gradient_rms,
            estimated_relative_error=compute_rms_magnitude(self.estimated_errors[:, is_selected]) /
            gradient_rms,
        )
        return wave_point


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


def evaluate_wave(
    *,
    positions: NDArray[Any],
    wavenumber: float,
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
    """Evaluate the plane wave `f = sin(wavenumber x_0)` and its gradient; its wavelength is `2 pi / wavenumber`."""
    x0_positions = positions[0]
    f_values = numpy.sin(wavenumber * x0_positions)
    true_gradient = numpy.zeros_like(positions)
    true_gradient[0] = wavenumber * numpy.cos(wavenumber * x0_positions)
    return f_values, true_gradient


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
    lower: float,
    upper: float,
    is_periodic: bool,
) -> search_neighbors.NeighborSearch:
    box_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=lower,
        upper=upper,
    )
    return search_neighbors.NeighborSearch(
        positions=positions,
        periodicity=(is_periodic, is_periodic, is_periodic),
        domain_bounds=(box_bounds, box_bounds, box_bounds),
    )


def fit_log10_slope(
    *,
    wave_points: list[WavePoint],
    y_values: list[float],
) -> fit_series.LinearFitSummary:
    """Fit a line to `log10(y_values)` against `log10` of the points per wavelength."""
    wave_series = series_types.GaussianSeries(
        x_values=numpy.array([_point.log10_points_per_wavelength for _point in wave_points]),
        y_values=numpy.log10(numpy.array(y_values)),
    )
    fit_summary = fit_series.fit_line(wave_series)
    return fit_summary


##
## === WAVE RESOLUTION TEST
##


class TestGradientWLSWaveResolution:
    """
    Read the unexplained fraction as a resolution: measure it, and the relative gradient errors, against the number of points per wavelength of a plane wave.

    A plane wave has one length scale, so its wavelength over the spacing between points says how well a cloud resolves it; on an even cloud the spacing is `(box volume / num points)^(1/3)`, on the uneven cloud the local spacing (see `NeighborSearch.compute_local_spacings`). Where the wave is resolved, the mean unexplained fraction should fall as the points per wavelength to the power -4, since the quadratic misses the third-order part of the wave, and the relative error as the power -1, as in the convergence vtest; the estimated error should track the true error, the WLS gradient minus the true gradient. Reading the mean unexplained fraction back to points per wavelength turns a threshold on the unexplained fraction into a resolution: the test reports where it crosses `DEFAULT_MAX_UNEXPLAINED_FRACTION`.
    """

    def __init__(
        self,
    ):
        self.seed: int = 42
        self.k_neighbors: int = 20
        ## the even cloud fills the periodic box `[0, 2 pi)^3`; each wavenumber fits a whole number of waves
        self.box_length: float = 2.0 * numpy.pi
        self.even_num_points: int = 32_000
        self.even_wavenumbers: list[float] = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 16.0]
        ## the uneven cloud extends to `outer_radius`; only points in the inner cube `|x_0|, |x_1|, |x_2| < inner_half_width` are checked
        self.uneven_num_points: int = 200_000
        self.core_radius: float = 0.5
        self.outer_radius: float = 8.0
        self.density_slope: float = 3.0
        self.inner_half_width: float = 3.5
        self.uneven_wavenumber: float = 4.0
        self.resolution_num_neighbors: int = 32
        self.log10_points_per_wavelength_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.3,
            upper=1.8,
        )
        self.num_resolution_bins: int = 10
        self.min_points_per_bin: int = 500
        ## slopes are fitted where the wave is resolved: at least this many points per wavelength
        self.min_resolved_points_per_wavelength: float = 7.5
        ## `log10(0)` is undefined, so an unexplained fraction of 0 is drawn at this floor
        self.log10_fraction_floor: float = -8.0
        self.max_shown_points: int = 5_000
        self.even_color: str = "orangered"
        self.uneven_color: str = "#3176c6"
        ## pass criteria
        self.fraction_slope_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-4.5,
            upper=-3.5,
        )
        self.error_slope_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-1.2,
            upper=-0.8,
        )
        self.min_resolved_estimate_ratio: float = 0.8

    def run(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=self.seed)
        even_positions = random_generator.uniform(
            low=0.0,
            high=self.box_length,
            size=(3, self.even_num_points),
        )
        even_neighbor_search = make_box_search(
            positions=even_positions,
            lower=0.0,
            upper=self.box_length,
            is_periodic=True,
        )
        even_spacing = self.box_length / self.even_num_points**(1.0 / 3.0)
        is_every_point = numpy.ones(
            shape=self.even_num_points,
            dtype=bool,
        )
        even_points: list[WavePoint] = []
        for wavenumber in self.even_wavenumbers:
            even_sample = self._measure_wave(
                neighbor_search=even_neighbor_search,
                wavenumber=wavenumber,
                local_spacings=numpy.full(
                    shape=self.even_num_points,
                    fill_value=even_spacing,
                ),
            )
            even_points.append(even_sample.summarise(is_every_point))
        uneven_positions = sample_uneven_positions(
            random_generator=random_generator,
            num_points=self.uneven_num_points,
            core_radius=self.core_radius,
            outer_radius=self.outer_radius,
            density_slope=self.density_slope,
        )
        uneven_neighbor_search = make_box_search(
            positions=uneven_positions,
            lower=-self.outer_radius,
            upper=self.outer_radius,
            is_periodic=False,
        )
        is_inner = numpy.all(
            numpy.abs(uneven_positions) < self.inner_half_width,
            axis=0,
        )
        uneven_sample = self._measure_wave(
            neighbor_search=uneven_neighbor_search,
            wavenumber=self.uneven_wavenumber,
            local_spacings=uneven_neighbor_search.compute_local_spacings(
                num_neighbors=self.resolution_num_neighbors,
            ),
        )
        uneven_points = self._bin_by_resolution(
            wave_sample=uneven_sample,
            is_inner=is_inner,
        )
        log10_threshold_points_per_wavelength = self._find_threshold_resolution(even_points)
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        self._plot_fractions(
            panel=panel_grid[0, 0],
            even_points=even_points,
            uneven_points=uneven_points,
            uneven_sample=uneven_sample,
            is_inner=is_inner,
            log10_threshold_points_per_wavelength=log10_threshold_points_per_wavelength,
        )
        self._plot_relative_errors(
            panel=panel_grid[0, 1],
            even_points=even_points,
            uneven_points=uneven_points,
            log10_threshold_points_per_wavelength=log10_threshold_points_per_wavelength,
        )
        manage_figure.place_axis_labels(
            panel=panel_grid[0, 1],
            y_label_side=box_positions.Positions.Side.Right,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "gradient_wls_wave_resolution.png",
        )
        self._check_results(
            even_points=even_points,
            uneven_points=uneven_points,
            log10_threshold_points_per_wavelength=log10_threshold_points_per_wavelength,
        )

    def _measure_wave(
        self,
        *,
        neighbor_search: search_neighbors.NeighborSearch,
        wavenumber: float,
        local_spacings: NDArray[Any],
    ) -> WaveSample:
        f_values, true_gradient = evaluate_wave(
            positions=neighbor_search.positions,
            wavenumber=wavenumber,
        )
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            f_values,
            neighbor_search=neighbor_search,
            k_neighbors=self.k_neighbors,
        )
        wavelength = 2.0 * numpy.pi / wavenumber
        wave_sample = WaveSample(
            log10_points_per_wavelength=numpy.log10(wavelength / local_spacings),
            unexplained_fractions=wls_gradient_farrays.unexplained_fraction_farray,
            true_errors=wls_gradient_farrays.grad_farray - true_gradient,
            estimated_errors=wls_gradient_farrays.estimated_error_farray,
            true_gradients=true_gradient,
        )
        return wave_sample

    def _bin_by_resolution(
        self,
        *,
        wave_sample: WaveSample,
        is_inner: NDArray[numpy.bool_],
    ) -> list[WavePoint]:
        bin_edges = numpy.linspace(
            start=self.log10_points_per_wavelength_bounds.lower,
            stop=self.log10_points_per_wavelength_bounds.upper,
            num=self.num_resolution_bins + 1,
        )
        wave_points: list[WavePoint] = []
        for bin_lower, bin_upper in zip(bin_edges[:-1], bin_edges[1:]):
            log10_points_per_wavelength = wave_sample.log10_points_per_wavelength
            is_in_bin = is_inner & (log10_points_per_wavelength
                                    >= bin_lower) & (log10_points_per_wavelength < bin_upper)
            num_points_in_bin = int(numpy.count_nonzero(is_in_bin))
            if num_points_in_bin < self.min_points_per_bin:
                continue
            wave_points.append(wave_sample.summarise(is_in_bin))
        return wave_points

    def _select_resolved(
        self,
        wave_points: list[WavePoint],
    ) -> list[WavePoint]:
        log10_min_resolved = numpy.log10(self.min_resolved_points_per_wavelength)
        resolved_points = [
            _point for _point in wave_points if (_point.log10_points_per_wavelength >= log10_min_resolved)
        ]
        return resolved_points

    def _find_threshold_resolution(
        self,
        even_points: list[WavePoint],
    ) -> float:
        """`log10` of the points per wavelength where the mean unexplained fraction on the even cloud crosses `DEFAULT_MAX_UNEXPLAINED_FRACTION`, interpolated in `log10`."""
        ## the mean unexplained fraction rises as the points per wavelength fall, so sort by it for the interpolation
        sorted_points = sorted(
            even_points,
            key=lambda _point: _point.mean_fraction,
        )
        log10_threshold_points_per_wavelength = numpy.interp(
            x=numpy.log10(farray_operators.DEFAULT_MAX_UNEXPLAINED_FRACTION),
            xp=[numpy.log10(_point.mean_fraction) for _point in sorted_points],
            fp=[_point.log10_points_per_wavelength for _point in sorted_points],
        )
        return float(log10_threshold_points_per_wavelength)

    def _plot_fractions(
        self,
        *,
        panel: manage_figure.Panel,
        even_points: list[WavePoint],
        uneven_points: list[WavePoint],
        uneven_sample: WaveSample,
        is_inner: NDArray[numpy.bool_],
        log10_threshold_points_per_wavelength: float,
    ) -> None:
        """Plot the unexplained fraction per point on the uneven cloud and its mean on both clouds against the points per wavelength, with the default threshold dashed."""
        inner_indices = numpy.flatnonzero(is_inner)[:self.max_shown_points]
        floored_fractions = numpy.maximum(
            uneven_sample.unexplained_fractions[inner_indices],
            10.0**self.log10_fraction_floor,
        )
        panel.scatter(
            x=uneven_sample.log10_points_per_wavelength[inner_indices],
            y=numpy.log10(floored_fractions),
            c=self.uneven_color,
            s=2.0,
            alpha=0.3,
            linewidths=0.0,
        )
        panel.scatter(
            x=[_point.log10_points_per_wavelength for _point in uneven_points],
            y=[numpy.log10(_point.mean_fraction) for _point in uneven_points],
            c=[self.uneven_color],
            marker="s",
            edgecolors="black",
            zorder=3,
        )
        panel.scatter(
            x=[_point.log10_points_per_wavelength for _point in even_points],
            y=[numpy.log10(_point.mean_fraction) for _point in even_points],
            c=[self.even_color],
            marker="o",
            edgecolors="black",
            zorder=4,
        )
        panel.axhline(
            y=numpy.log10(farray_operators.DEFAULT_MAX_UNEXPLAINED_FRACTION),
            color="black",
            linestyle="--",
        )
        ## the line stops above the legend
        panel.axvline(
            x=log10_threshold_points_per_wavelength,
            ymin=0.3,
            color="black",
            linestyle=":",
        )
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o", "s", "o"],
            labels=[
                "each point, uneven",
                r"$\langle \cdot \rangle_i$, uneven",
                r"$\langle \cdot \rangle_i$, even",
            ],
            colors=[self.uneven_color, self.uneven_color, self.even_color],
            anchor_point_fraction=(0.0, 0.0),
            anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
        )
        panel.set_xlabel(r"$\log_{10}(\text{wavelength} / \text{local spacing})$")
        panel.set_ylabel(r"$\log_{10}(\text{unexplained} / \text{total variation})$")

    def _plot_relative_errors(
        self,
        *,
        panel: manage_figure.Panel,
        even_points: list[WavePoint],
        uneven_points: list[WavePoint],
        log10_threshold_points_per_wavelength: float,
    ) -> None:
        """Plot the true (filled) and estimated (open) relative gradient errors against the points per wavelength."""
        for wave_points, color, marker, zorder in [
            (uneven_points, self.uneven_color, "s", 3),
            (even_points, self.even_color, "o", 4),
        ]:
            log10_points_per_wavelength = [_point.log10_points_per_wavelength for _point in wave_points]
            panel.scatter(
                x=log10_points_per_wavelength,
                y=[numpy.log10(_point.true_relative_error) for _point in wave_points],
                c=[color],
                marker=marker,
                edgecolors="black",
                zorder=zorder,
            )
            panel.scatter(
                x=log10_points_per_wavelength,
                y=[numpy.log10(_point.estimated_relative_error) for _point in wave_points],
                facecolors="none",
                edgecolors=[color],
                marker=marker,
                zorder=zorder,
            )
        ## the line stops above the legends
        panel.axvline(
            x=log10_threshold_points_per_wavelength,
            ymin=0.2,
            color="black",
            linestyle=":",
        )
        ## filled and open markers need one legend each
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o"],
            labels=[r"true error, $\nabla f^* - \nabla f$"],
            colors=["black"],
            anchor_point_fraction=(0.0, 0.08),
            anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
        )
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o"],
            labels=[r"estimated error, $\nabla f^* - \nabla f^*_\text{quadratic}$"],
            colors=["black"],
            markers_are_open=True,
            anchor_point_fraction=(0.0, 0.0),
            anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
        )
        panel.set_xlabel(r"$\log_{10}(\text{wavelength} / \text{local spacing})$")
        panel.set_ylabel(
            r"$\log_{10}\big(\langle |\cdot|^2 \rangle_i^{1/2} / \langle |\nabla f|^2 \rangle_i^{1/2}\big)$",
        )

    def _check_results(
        self,
        *,
        even_points: list[WavePoint],
        uneven_points: list[WavePoint],
        log10_threshold_points_per_wavelength: float,
    ) -> None:
        summary_items: dict[str, str] = {}
        slopes_are_in_bounds: list[bool] = []
        estimates_track: list[bool] = []
        for cloud_name, wave_points in [("even", even_points), ("uneven", uneven_points)]:
            resolved_points = self._select_resolved(wave_points)
            fraction_fit = fit_log10_slope(
                wave_points=resolved_points,
                y_values=[_point.mean_fraction for _point in resolved_points],
            )
            error_fit = fit_log10_slope(
                wave_points=resolved_points,
                y_values=[_point.true_relative_error for _point in resolved_points],
            )
            fraction_slope = fraction_fit.slope.value
            error_slope = error_fit.slope.value
            fraction_slope_is_in_bounds = (
                self.fraction_slope_bounds.lower < fraction_slope < self.fraction_slope_bounds.upper
            )
            error_slope_is_in_bounds = (
                self.error_slope_bounds.lower < error_slope < self.error_slope_bounds.upper
            )
            slopes_are_in_bounds.append(fraction_slope_is_in_bounds and error_slope_is_in_bounds)
            estimate_ratios = [
                _point.estimated_relative_error / _point.true_relative_error for _point in resolved_points
            ]
            estimates_track.append(min(estimate_ratios) > self.min_resolved_estimate_ratio)
            summary_items[f"{cloud_name}, points per wavelength"] = ", ".join(
                f"{10**_point.log10_points_per_wavelength:.1f}" for _point in wave_points
            )
            summary_items[f"{cloud_name}, mean unexplained fraction"] = ", ".join(
                f"{_point.mean_fraction:.1e}" for _point in wave_points
            )
            summary_items[f"{cloud_name}, relative true error"] = ", ".join(
                f"{_point.true_relative_error:.3f}" for _point in wave_points
            )
            summary_items[f"{cloud_name}, relative estimated error"] = ", ".join(
                f"{_point.estimated_relative_error:.3f}" for _point in wave_points
            )
            summary_items[
                f"{cloud_name}, resolved slopes of mean unexplained fraction and relative true error"
            ] = (
                f"{fraction_slope:.2f} +/- {fraction_fit.slope.sigma:.2f}, {error_slope:.2f} +/- {error_fit.slope.sigma:.2f}"
            )
        threshold_points_per_wavelength = 10**log10_threshold_points_per_wavelength
        summary_items[
            "even, points per wavelength where the mean unexplained fraction = DEFAULT_MAX_UNEXPLAINED_FRACTION"
        ] = (f"{threshold_points_per_wavelength:.1f}")
        assert all(
            slopes_are_in_bounds,
        ), f"unexplained fraction or relative error does not scale as expected; {summary_items}."
        assert all(
            estimates_track,
        ), f"estimated error does not track the true error where the wave is resolved; {summary_items}."
        manage_log.log_outcome(
            "Gradient WLS unexplained fraction against wave resolution: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
            items=summary_items,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestGradientWLSWaveResolution()
    test.run()

## } V-TEST
