## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (remote)
from heimdall import bounds_types
from huginn import manage_log

## local
from jormi.ww_arrays import compute_norms
from jormi.ww_data import fit_series, series_types
from jormi.ww_fields.point_cloud.fields_3d import domain_models as point_cloud_domain_models
from jormi.ww_fields.point_cloud.fields_3d import field_models as point_cloud_field_models
from jormi.ww_fields.point_cloud.fields_3d import resample_onto_uniform_grid
from jormi.ww_fields.uniform_grid.fields_3d import domain_models as uniform_grid_domain_models
from jormi.ww_fields.uniform_grid.fields_3d import field_models as uniform_grid_field_models
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    latex_labels,
    manage_figure,
    plot_data,
    style_figure,
)
from jormi.ww_types import box_positions

##
## === HELPER FUNCTIONS
##


def compute_periodic_values(
    *,
    x0_positions: NDArray[Any],
    x1_positions: NDArray[Any],
    x2_positions: NDArray[Any],
) -> NDArray[Any]:
    """`f = sin(x_0) + cos(2 x_1) + sin(x_2)`; varies along every axis and periodic on `[0, 2 pi)`."""
    return numpy.sin(x0_positions) + numpy.cos(2.0 * x1_positions) + numpy.sin(x2_positions)


##
## === NUMERICAL CONVERGENCE TEST
##


class TestResampleNearestCellConvergence:
    """
    The nearest cell method gives a grid cell the value at a point a small distance away, so on a
    smooth field its error should shrink in proportion to the spacing between the points of the cloud.
    Each cloud is scattered evenly in a periodic domain and resampled onto the same grid, and the error
    is the resampled field minus the exact field at every grid cell centre.
    """

    def __init__(
        self,
    ):
        self.seed: int = 42
        self.domain_length: float = 2.0 * numpy.pi
        self.num_cells_per_axis: int = 64
        self.num_points_to_test: list[int] = [2_000, 8_000, 32_000, 128_000, 512_000]
        ## pass criterion on the slope of log10 error against log10 resolution: first order
        self.slope_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-1.1,
            upper=-0.9,
        )

    def run(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=self.seed)
        uniform_grid_domain_3d = self._make_uniform_grid_domain()
        x0_centers, x1_centers, x2_centers = numpy.meshgrid(
            *uniform_grid_domain_3d.cell_centers,
            indexing="ij",
        )
        exact_sarray_3d = compute_periodic_values(
            x0_positions=x0_centers,
            x1_positions=x1_centers,
            x2_positions=x2_centers,
        )
        log10_resolutions: list[float] = []
        log10_rms_errors: list[float] = []
        resampled_sarrays_3d: list[NDArray[Any]] = []
        for num_points in self.num_points_to_test:
            sfield_pointcloud = self._sample_cloud(
                random_generator=random_generator,
                num_points=num_points,
                uniform_grid_domain_3d=uniform_grid_domain_3d,
            )
            sfield_3d = resample_onto_uniform_grid.resample_sfield_by_nearest_cell(
                sfield_pointcloud,
                uniform_grid_domain_3d=uniform_grid_domain_3d,
            )
            resampled_sarray_3d = uniform_grid_field_models.extract_3d_sarray(sfield_3d)
            rms_error = compute_norms.compute_rms(resampled_sarray_3d - exact_sarray_3d)
            typical_spacing = (uniform_grid_domain_3d.total_volume / num_points)**(1.0 / 3.0)
            log10_resolutions.append(float(-numpy.log10(typical_spacing)))
            log10_rms_errors.append(float(numpy.log10(rms_error)))
            resampled_sarrays_3d.append(resampled_sarray_3d)
        log10_error_series = series_types.GaussianSeries(
            x_values=numpy.array(log10_resolutions),
            y_values=numpy.array(log10_rms_errors),
        )
        fit_summary = fit_series.fit_line(log10_error_series)
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=3,
            panel_aspect_ratio=1.0,
        )
        self._plot_middle_slice(
            panel=panel_grid[0, 0],
            sarray_3d=exact_sarray_3d,
            label="exact",
        )
        panel_grid[0, 0].set_ylabel(r"$x_1$")
        num_points_label = latex_labels.format_power_of_ten(self.num_points_to_test[1])
        self._plot_middle_slice(
            panel=panel_grid[0, 1],
            sarray_3d=resampled_sarrays_3d[1],
            label=rf"resampled, $N = {num_points_label.content}$",
        )
        self._plot_error_scaling(
            panel=panel_grid[0, 2],
            log10_error_series=log10_error_series,
            fit_summary=fit_summary,
        )
        file_path = Path(__file__).parent / "resample_nearest_cell_convergence.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=file_path,
        )
        self._check_results(fit_summary=fit_summary)

    def _make_uniform_grid_domain(
        self,
    ) -> uniform_grid_domain_models.UniformGridDomain_3D:
        axis_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=self.domain_length,
        )
        return uniform_grid_domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            resolution=(self.num_cells_per_axis, self.num_cells_per_axis, self.num_cells_per_axis),
            domain_bounds=(axis_bounds, axis_bounds, axis_bounds),
        )

    def _sample_cloud(
        self,
        *,
        random_generator: numpy.random.Generator,
        num_points: int,
        uniform_grid_domain_3d: uniform_grid_domain_models.UniformGridDomain_3D,
    ) -> point_cloud_field_models.ScalarField_PointCloud:
        """`f` at `num_points` points scattered evenly over the domain of the grid."""
        positions = random_generator.uniform(
            low=0.0,
            high=self.domain_length,
            size=(3, num_points),
        )
        point_cloud_domain_3d = point_cloud_domain_models.PointCloudDomain_3D(
            periodicity=uniform_grid_domain_3d.periodicity,
            domain_bounds=uniform_grid_domain_3d.domain_bounds,
            positions=positions,
        )
        f_sarray = compute_periodic_values(
            x0_positions=positions[0],
            x1_positions=positions[1],
            x2_positions=positions[2],
        )
        return point_cloud_field_models.ScalarField_PointCloud.from_pointcloud_sarray(
            sarray_pointcloud=f_sarray,
            point_cloud_domain=point_cloud_domain_3d,
            field_name="f",
            latex_label="f",
        )

    def _plot_middle_slice(
        self,
        *,
        panel: manage_figure.Panel,
        sarray_3d: NDArray[Any],
        label: str,
    ) -> None:
        """The plane of grid cells just above `x_2 = pi`, coloured by `f`."""
        axis_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=self.domain_length,
        )
        palette = plot_data.plot_2d_array(
            panel=panel,
            array_2d=sarray_3d[:, :, self.num_cells_per_axis // 2],
            array_axes=plot_data.ArrayAxes(
                data_format="xy",
                axis0_bounds=axis_bounds,
                axis1_bounds=axis_bounds,
            ),
            colorbar_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=-2.5,
                upper=2.5,
            ),
            palette_config=add_color.SequentialPaletteConfig(palette_name="cmr.ocean"),
            add_colorbar=False,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=label,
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
        panel.set_xlabel(r"$x_0$")

    def _plot_error_scaling(
        self,
        *,
        panel: manage_figure.Panel,
        log10_error_series: series_types.GaussianSeries,
        fit_summary: fit_series.LinearFitSummary,
    ) -> None:
        """Error averaged over the grid against the resolution of the cloud, which grows to the right."""
        annotate_panel.overlay_curve(
            panel=panel,
            x_values=log10_error_series.x_values,
            y_values=fit_summary.evaluate_fit(log10_error_series.x_values),
            color="black",
            linestyle="--",
        )
        panel.scatter(
            x=log10_error_series.x_values,
            y=log10_error_series.y_values,
            color="orangered",
            edgecolors="black",
            zorder=3,
        )
        panel.set_xlabel(r"$\log_{10}(1 / \Delta x)$")
        panel.set_ylabel(r"$\log_{10}(\langle (f^* - f)^2 \rangle^{1/2})$")
        manage_figure.place_axis_labels(
            panel=panel,
            y_label_side=box_positions.Positions.Side.Right,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.95,
            y_pos_fraction=0.95,
            label=rf"slope: ${fit_summary.slope.value:.2f}$",
            x_alignment=box_positions.Positions.Side.Right,
            y_alignment=box_positions.Positions.Side.Top,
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
        is_first_order = slope_is_above_lower and slope_is_below_upper
        assert is_first_order, (
            f"nearest cell error is not first order in the point spacing; fitted slope={slope_label}."
        )
        manage_log.log_outcome(
            "Resample nearest cell convergence: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={"fitted slope": slope_label},
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestResampleNearestCellConvergence()
    test.run()

## } V-TEST
