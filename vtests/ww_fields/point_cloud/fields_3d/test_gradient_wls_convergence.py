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
    latex_labels,
    manage_figure,
    plot_data,
    style_figure,
)

## local
from jormi.ww_arrays import compute_norms, estimate_distributions
from jormi.ww_arrays.farray_algebra import vector_operators
from jormi.ww_data import fit_series, series_types
from jormi.ww_fields.point_cloud.fields_3d import (
    domain_models,
    field_models,
    field_operators,
)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SampledCloud:
    """One cloud: `f` at the positions of its domain, the estimate of its gradient there, and the error of that estimate."""

    f_sfield: field_models.ScalarField_PointCloud
    estimated_grad_f_vfield: field_models.VectorField_PointCloud
    grad_f_error_magnitude_sfield: field_models.ScalarField_PointCloud

    @property
    def num_points(
        self,
    ) -> int:
        return self.f_sfield.domain.num_cells


##
## === HELPER FUNCTIONS
##


def generate_periodic_sfield(
    point_cloud_domain_3d: domain_models.PointCloudDomain_3D,
) -> field_models.ScalarField_PointCloud:
    """`f = sin(x_0) + cos(2 x_1) + sin(x_2)` at the positions of the domain; curved along every axis and periodic on `[0, 2 pi)`."""
    x0_positions, x1_positions, x2_positions = point_cloud_domain_3d.positions
    f_sarray = numpy.sin(x0_positions) + numpy.cos(2.0 * x1_positions) + numpy.sin(x2_positions)
    return field_models.ScalarField_PointCloud.from_pointcloud_sarray(
        sarray_pointcloud=f_sarray,
        point_cloud_domain=point_cloud_domain_3d,
        field_name="f",
        latex_label="f",
    )


def generate_true_grad_vfield(
    point_cloud_domain_3d: domain_models.PointCloudDomain_3D,
) -> field_models.VectorField_PointCloud:
    """The gradient of `f`, worked out by hand, at the positions of the domain."""
    x0_positions, x1_positions, x2_positions = point_cloud_domain_3d.positions
    grad_f_varray = numpy.stack(
        [
            numpy.cos(x0_positions),
            -2.0 * numpy.sin(2.0 * x1_positions),
            numpy.cos(x2_positions),
        ],
    )
    return field_models.VectorField_PointCloud.from_pointcloud_varray(
        varray_pointcloud=grad_f_varray,
        point_cloud_domain=point_cloud_domain_3d,
        field_name="true_grad_f",
        latex_label=r"\nabla f",
    )


def compute_typical_spacing(
    *,
    num_points: int,
    domain_volume: float,
) -> float:
    """Spacing between `num_points` points scattered evenly in `domain_volume`: `(domain_volume / num_points)^(1/3)`."""
    return float((domain_volume / num_points)**(1.0 / 3.0))


##
## === NUMERICAL CONVERGENCE TEST
##


class TestGradientWLSConvergence:
    """
    WLS fits a local linear model, so it recovers a linear field exactly at any resolution
    (covered by the utest); a curved field is needed to see the estimate improve as the
    points get denser. The domain is periodic, so every point has neighbours on all sides
    and every point is checked. The error is the WLS gradient minus the true gradient, and the
    resolution is one over the typical spacing between points.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.domain_length: float = 2.0 * numpy.pi
        self.k_neighbors: int = 20
        self.num_points_to_test: list[int] = [2_000, 4_000, 8_000, 16_000, 32_000, 64_000]
        ## data panels: a thin slice through the domain centre, and the points near a line along `x_0` inside it
        self.slice_half_width: float = 0.15
        self.line_radius: float = 0.25
        ## error distributions
        self.num_error_bins: int = 25
        ## pass criterion on the slope of log10 error against log10 resolution: above the upper
        ## bound is no real convergence, below the lower suggests an overfit rather than real convergence
        self.slope_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-1.5,
            upper=-0.8,
        )

    def run(
        self,
    ) -> None:
        sampled_clouds = self._sample_clouds()
        domain_volume = self.domain_length**3
        typical_spacings: list[float] = []
        rms_errors: list[float] = []
        for sampled_cloud in sampled_clouds:
            typical_spacing = compute_typical_spacing(
                num_points=sampled_cloud.num_points,
                domain_volume=domain_volume,
            )
            grad_f_error_magnitude_sarray = field_models.extract_pointcloud_sarray(
                sampled_cloud.grad_f_error_magnitude_sfield,
            )
            rms_error = compute_norms.compute_rms(grad_f_error_magnitude_sarray)
            typical_spacings.append(typical_spacing)
            rms_errors.append(rms_error)
        ## resolution is the inverse of the typical spacing, so it grows with `N`
        log10_resolutions = -numpy.log10(numpy.array(typical_spacings))
        log10_rms_errors = numpy.log10(numpy.array(rms_errors))
        log10_error_series = series_types.GaussianSeries(
            x_values=log10_resolutions,
            y_values=log10_rms_errors,
        )
        fit_summary = fit_series.fit_line(log10_error_series)
        log10_num_points_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=float(numpy.log10(self.num_points_to_test[0])),
            upper=float(numpy.log10(self.num_points_to_test[-1])),
        )
        palette_bounds = bounds_types.IncreasingBounds(
            lower=0.25,
            upper=0.9,
        )
        num_points_palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(
                palette_name="cmr.dusk",
                palette_bounds=palette_bounds,
            ),
            value_bounds=log10_num_points_bounds,
        )
        series_colors = [
            num_points_palette.get_color(float(numpy.log10(_sampled_cloud.num_points)))
            for _sampled_cloud in sampled_clouds
        ]
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=2,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        self._plot_field_slice(
            panel=panel_grid[0, 0],
            sampled_cloud=sampled_clouds[-1],
        )
        self._plot_gradient_along_line(
            panel=panel_grid[1, 0],
            sampled_clouds=[sampled_clouds[0], sampled_clouds[-1]],
            series_colors=["cornflowerblue", "orangered"],
            series_marker_sizes=[3.5, 2.0],
        )
        self._plot_error_scaling(
            panel=panel_grid[0, 1],
            log10_resolutions=log10_resolutions,
            log10_rms_errors=log10_rms_errors,
            fit_summary=fit_summary,
            num_points_to_test=self.num_points_to_test,
            series_colors=series_colors,
        )
        self._plot_error_pdfs(
            panel=panel_grid[1, 1],
            sampled_clouds=sampled_clouds,
            series_colors=series_colors,
        )
        file_path = Path(__file__).parent / "gradient_wls_convergence.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=file_path,
        )
        self._check_results(fit_summary=fit_summary)

    def _sample_clouds(
        self,
    ) -> list[SampledCloud]:
        random_generator = numpy.random.default_rng(seed=self.seed)
        axis_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=self.domain_length,
        )
        domain_bounds = (axis_bounds, axis_bounds, axis_bounds)
        sampled_clouds: list[SampledCloud] = []
        for num_points in self.num_points_to_test:
            positions = random_generator.uniform(
                low=0.0,
                high=self.domain_length,
                size=(3, num_points),
            )
            point_cloud_domain_3d = domain_models.PointCloudDomain_3D(
                periodicity=(True, True, True),
                domain_bounds=domain_bounds,
                positions=positions,
            )
            f_sfield = generate_periodic_sfield(point_cloud_domain_3d)
            wls_gradient_fields = field_operators.compute_sfield_gradient(
                f_sfield,
                field_name="estimated_grad_f",
                latex_label=r"\nabla f^*",
                k_neighbors=self.k_neighbors,
            )
            estimated_grad_f_vfield = wls_gradient_fields.grad_vfield
            true_grad_f_vfield = generate_true_grad_vfield(point_cloud_domain_3d)
            estimated_grad_f_varray = field_models.extract_pointcloud_varray(estimated_grad_f_vfield)
            true_grad_f_varray = field_models.extract_pointcloud_varray(true_grad_f_vfield)
            grad_f_error_magnitude_sarray = vector_operators.compute_varray_magnitude(
                estimated_grad_f_varray - true_grad_f_varray,
            )
            grad_f_error_magnitude_sfield = field_models.ScalarField_PointCloud.from_pointcloud_sarray(
                sarray_pointcloud=grad_f_error_magnitude_sarray,
                point_cloud_domain=point_cloud_domain_3d,
                field_name="grad_f_error_magnitude",
                latex_label=r"|\nabla f^* - \nabla f|",
            )
            sampled_cloud = SampledCloud(
                f_sfield=f_sfield,
                estimated_grad_f_vfield=estimated_grad_f_vfield,
                grad_f_error_magnitude_sfield=grad_f_error_magnitude_sfield,
            )
            sampled_clouds.append(sampled_cloud)
        return sampled_clouds

    def _plot_field_slice(
        self,
        *,
        panel: manage_figure.Panel,
        sampled_cloud: SampledCloud,
    ) -> None:
        """The densest cloud in a thin slice through the domain centre, coloured by `f`."""
        domain_centre = 0.5 * self.domain_length
        x0_positions, x1_positions, x2_positions = sampled_cloud.f_sfield.domain.positions
        f_sarray = field_models.extract_pointcloud_sarray(sampled_cloud.f_sfield)
        is_in_slice = (numpy.abs(x2_positions - domain_centre) < self.slice_half_width)
        value_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-3.0,
            upper=3.0,
        )
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(palette_name="cmr.ocean"),
            value_bounds=value_bounds,
        )
        panel.scatter(
            x=x0_positions[is_in_slice],
            y=x1_positions[is_in_slice],
            c=f_sarray[is_in_slice],
            cmap=palette.mpl_cmap,
            norm=palette.mpl_norm,
            s=5.0,
            linewidths=0.0,
        )
        num_points_label = latex_labels.format_power_of_ten(sampled_cloud.num_points)
        slice_label = rf"$\{{(x_0, x_1) : |x_2 - \pi| < {self.slice_half_width}\}}$, $N = {num_points_label.content}$"
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=slice_label,
            x_alignment=box_positions.Positions.Center.Center,
            y_alignment=box_positions.Positions.Side.Top,
            box_alpha=0.7,
        )
        add_color.add_inset_colorbar(
            panel=panel,
            palette=palette,
            label=r"$f$",
            colorbar_corner=box_positions.Positions.Corner.BottomRight,
            box_alpha=0.7,
        )
        panel.set_xlim((0.0, self.domain_length))
        panel.set_ylim((0.0, self.domain_length))
        panel.set_xlabel(r"$x_0$")
        panel.set_ylabel(r"$x_1$")
        manage_figure.place_axis_labels(
            panel=panel,
            x_label_side=box_positions.Positions.Side.Top,
        )

    def _plot_gradient_along_line(
        self,
        *,
        panel: manage_figure.Panel,
        sampled_clouds: list[SampledCloud],
        series_colors: list[annotate_panel.ColorType],
        series_marker_sizes: list[float],
    ) -> None:
        """The WLS estimate of `df/dx_0 = cos(x_0)` at the points within `line_radius` of the line `x_1 = x_2 = pi`."""
        x_line = numpy.linspace(
            start=0.0,
            stop=self.domain_length,
            num=400,
        )
        exact_x_gradient = numpy.cos(x_line)
        annotate_panel.overlay_curve(
            panel=panel,
            x_values=x_line,
            y_values=exact_x_gradient,
            color="black",
            linestyle="-",
        )
        domain_centre = 0.5 * self.domain_length
        series_labels: list[str] = []
        for sampled_cloud, series_color, series_marker_size in zip(
                sampled_clouds,
                series_colors,
                series_marker_sizes,
        ):
            x0_positions, x1_positions, x2_positions = sampled_cloud.f_sfield.domain.positions
            estimated_grad_f_varray = field_models.extract_pointcloud_varray(
                sampled_cloud.estimated_grad_f_vfield,
            )
            distances_from_line = numpy.hypot(
                x1_positions - domain_centre,
                x2_positions - domain_centre,
            )
            is_near_line = (distances_from_line < self.line_radius)
            num_points_label = latex_labels.format_power_of_ten(sampled_cloud.num_points)
            series_labels.append(rf"$(\partial f / \partial x_0)^*(N = {num_points_label.content})$")
            panel.plot(
                x0_positions[is_near_line],
                estimated_grad_f_varray[0, is_near_line],
                marker="o",
                ms=series_marker_size,
                ls="",
                color=series_color,
            )
        line_label = rf"$\{{x_0 : \|(x_1, x_2) - (\pi, \pi)\| < {self.line_radius}\}}$"
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.05,
            label=line_label,
            x_alignment=box_positions.Positions.Center.Center,
            y_alignment=box_positions.Positions.Side.Bottom,
            box_alpha=0.7,
        )
        panel.set_xlim((0.0, self.domain_length))
        panel.set_xlabel(r"$x_0$")
        panel.set_ylabel(r"$\partial f / \partial x_0 \,|_{x_1 = x_2 = \pi}$")
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["-", *(["o"] * len(series_labels))],
            labels=[r"$\partial f / \partial x_0$", *series_labels],
            colors=["black", *series_colors],
            anchor_point_fraction=(0.5, 1.0),
            anchor_at_corner=box_positions.Positions.Edge.Top,
        )

    def _plot_error_scaling(
        self,
        *,
        panel: manage_figure.Panel,
        log10_resolutions: NDArray[Any],
        log10_rms_errors: NDArray[Any],
        fit_summary: fit_series.LinearFitSummary,
        num_points_to_test: list[int],
        series_colors: list[annotate_panel.ColorType],
    ) -> None:
        """Error averaged over the points against the resolution, which grows to the right as in the uniform-grid vtest."""
        fitted_log10_rms_errors = fit_summary.evaluate_fit(log10_resolutions)
        fit_label = rf"slope: ${fit_summary.slope.value:.2f} \pm {fit_summary.slope.sigma:.2f}$"
        annotate_panel.overlay_curve(
            panel=panel,
            x_values=log10_resolutions,
            y_values=fitted_log10_rms_errors,
            color="black",
            linestyle="--",
        )
        panel.scatter(
            x=log10_resolutions,
            y=log10_rms_errors,
            c=series_colors,
            marker="o",
            edgecolors="black",
            zorder=3,
        )
        panel.set_xlabel(
            r"$\log_{10}(1 / \Delta x)$",
            labelpad=8.0,
        )
        panel.set_ylabel(r"$\log_{10}\big(\langle |\nabla f^* - \nabla f|^2 \rangle_i^{1/2}\big)$")
        manage_figure.place_axis_labels(
            panel=panel,
            x_label_side=box_positions.Positions.Side.Top,
            y_label_side=box_positions.Positions.Side.Right,
        )
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["--"],
            labels=[fit_label],
            colors=["black"],
        )
        num_points_labels = [
            latex_labels.format_power_of_ten(_num_points) for _num_points in num_points_to_test
        ]
        series_labels = [rf"$N = {_num_points_label.content}$" for _num_points_label in num_points_labels]
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o"] * len(series_labels),
            labels=series_labels,
            colors=series_colors,
            anchor_point_fraction=(0.0, 0.0),
            anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
        )

    def _plot_error_pdfs(
        self,
        *,
        panel: manage_figure.Panel,
        sampled_clouds: list[SampledCloud],
        series_colors: list[annotate_panel.ColorType],
    ) -> None:
        """The error at every point, binned in `log10` across the range of each cloud; the whole distribution moves left as `N` grows."""
        for sampled_cloud, series_color in zip(
                sampled_clouds,
                series_colors,
        ):
            grad_f_error_magnitude_sarray = field_models.extract_pointcloud_sarray(
                sampled_cloud.grad_f_error_magnitude_sfield,
            )
            log10_errors = numpy.log10(grad_f_error_magnitude_sarray)
            estimated_pdf = estimate_distributions.estimate_pdf(
                values=log10_errors,
                num_bins=self.num_error_bins,
            )
            plot_data.plot_pdf(
                panel=panel,
                bin_edges=estimated_pdf.bins.bin_edges,
                densities=estimated_pdf.densities,
                color=series_color,
            )
        panel.set_xlabel(r"$\log_{10}(|\nabla f^* - \nabla f|)$")
        panel.set_ylabel(r"$\log_{10}\Big[p\big[\log_{10}(|\nabla f^* - \nabla f|)\big]\Big]$")
        manage_figure.place_axis_labels(
            panel=panel,
            y_label_side=box_positions.Positions.Side.Right,
        )

    def _check_results(
        self,
        *,
        fit_summary: fit_series.LinearFitSummary,
    ) -> None:
        fitted_slope = fit_summary.slope
        slope_label = f"{fitted_slope.value:.2f} +/- {fitted_slope.sigma:.2f}"
        slope_is_above_lower = (self.slope_bounds.lower < fitted_slope.value)
        slope_is_below_upper = (fitted_slope.value < self.slope_bounds.upper)
        is_converged = slope_is_above_lower and slope_is_below_upper
        assert is_converged, (
            f"WLS gradient error did not shrink as the points got denser; fitted slope={slope_label}."
        )
        manage_log.log_outcome(
            "Gradient WLS convergence: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={"fitted slope": slope_label},
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestGradientWLSConvergence()
    test.run()

## } V-TEST
