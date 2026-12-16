## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

from matplotlib import pyplot as mpl_pyplot
from numpy.typing import NDArray

## local
from jormi.ww_arrays import estimate_distributions
from jormi.ww_plots import manage_figure, plot_data
from jormi.ww_types import bounds_types

##
## === CONSTANTS
##

_AXIS0_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
_AXIS1_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=-2.0,
    upper=2.0,
)

##
## === TEST SUITE
##


class TestArrayAxes(unittest.TestCase):

    def test_xy_maps_axis0_to_x(
        self,
    ):
        array_axes = plot_data.ArrayAxes(
            data_format="xy",
            axis0_bounds=_AXIS0_BOUNDS,
            axis1_bounds=_AXIS1_BOUNDS,
        )
        self.assertEqual(
            array_axes.x_bounds,
            _AXIS0_BOUNDS,
        )
        self.assertEqual(
            array_axes.y_bounds,
            _AXIS1_BOUNDS,
        )

    def test_ij_maps_axis0_to_y(
        self,
    ):
        array_axes = plot_data.ArrayAxes(
            data_format="ij",
            axis0_bounds=_AXIS0_BOUNDS,
            axis1_bounds=_AXIS1_BOUNDS,
        )
        self.assertEqual(
            array_axes.x_bounds,
            _AXIS1_BOUNDS,
        )
        self.assertEqual(
            array_axes.y_bounds,
            _AXIS0_BOUNDS,
        )

    def test_rejects_unknown_data_format(
        self,
    ):
        with self.assertRaises(ValueError):
            plot_data.ArrayAxes(
                data_format="yx",  # pyright: ignore[reportArgumentType]
                axis0_bounds=_AXIS0_BOUNDS,
                axis1_bounds=_AXIS1_BOUNDS,
            )

    def test_rejects_bounds_as_tuple(
        self,
    ):
        with self.assertRaises(TypeError):
            plot_data.ArrayAxes(
                data_format="xy",
                axis0_bounds=(0.0, 1.0),  # pyright: ignore[reportArgumentType]
                axis1_bounds=_AXIS1_BOUNDS,
            )


class TestPlot2DArrayAxisLimits(unittest.TestCase):

    def _draw_and_get_axis_limits(
        self,
        *,
        data_format: plot_data.DataFormat,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        figure, panel = manage_figure.create_figure()
        plot_data.plot_2d_array(
            panel=panel,
            array_2d=numpy.ones((4, 8)),
            array_axes=plot_data.ArrayAxes(
                data_format=data_format,
                axis0_bounds=_AXIS0_BOUNDS,
                axis1_bounds=_AXIS1_BOUNDS,
            ),
            add_colorbar=False,
        )
        x_limits = panel.get_xlim()
        y_limits = panel.get_ylim()
        mpl_pyplot.close(figure)
        return (
            (float(x_limits[0]), float(x_limits[1])),
            (float(y_limits[0]), float(y_limits[1])),
        )

    def test_xy_draws_axis0_along_x(
        self,
    ):
        x_limits, y_limits = self._draw_and_get_axis_limits(data_format="xy")
        self.assertEqual(
            x_limits,
            (0.0, 1.0),
        )
        self.assertEqual(
            y_limits,
            (-2.0, 2.0),
        )

    def test_ij_draws_axis0_along_y(
        self,
    ):
        x_limits, y_limits = self._draw_and_get_axis_limits(data_format="ij")
        self.assertEqual(
            x_limits,
            (-2.0, 2.0),
        )
        self.assertEqual(
            y_limits,
            (0.0, 1.0),
        )


class TestInferredColorbarBounds(unittest.TestCase):

    def _draw_and_get_value_bounds(
        self,
        *,
        array_2d: NDArray[numpy.float64],
    ) -> tuple[float, float]:
        figure, panel = manage_figure.create_figure()
        palette = plot_data.plot_2d_array(
            panel=panel,
            array_2d=array_2d,
            array_axes=plot_data.ArrayAxes(
                data_format="ij",
                axis0_bounds=_AXIS0_BOUNDS,
                axis1_bounds=_AXIS1_BOUNDS,
            ),
            add_colorbar=False,
        )
        mpl_pyplot.close(figure)
        mpl_norm = palette.mpl_norm
        assert mpl_norm.vmin is not None
        assert mpl_norm.vmax is not None
        return (float(mpl_norm.vmin), float(mpl_norm.vmax))

    def test_bounds_contain_negative_data(
        self,
    ):
        array_2d = numpy.array([[-10.0, -5.0], [-2.0, -1.0]])
        min_value, max_value = self._draw_and_get_value_bounds(array_2d=array_2d)
        self.assertLess(min_value, -10.0)
        self.assertGreater(max_value, -1.0)

    def test_bounds_contain_positive_data(
        self,
    ):
        array_2d = numpy.array([[1.0, 2.0], [5.0, 10.0]])
        min_value, max_value = self._draw_and_get_value_bounds(array_2d=array_2d)
        self.assertAlmostEqual(min_value, 0.99)
        self.assertAlmostEqual(max_value, 10.1)


class TestPlotPDF(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def _draw_step_segments(
        self,
        *,
        estimated_pdf: estimate_distributions.EstimatedPDF,
    ) -> list[NDArray[numpy.float64]]:
        _, panel = manage_figure.create_figure()
        step_patch = plot_data.plot_pdf(
            panel=panel,
            estimated_pdf=estimated_pdf,
        )
        step_polygons = step_patch.get_path().to_polygons(closed_only=False)
        return [numpy.asarray(_polygon, dtype=numpy.float64) for _polygon in step_polygons]

    def test_outline_starts_and_ends_at_the_data(
        self,
    ):
        estimated_pdf = estimate_distributions.EstimatedPDF(
            bin_centers=numpy.array([0.0, 1.0, 2.0]),
            densities=numpy.array([0.2, 0.5, 0.3]),
        )
        step_segments = self._draw_step_segments(estimated_pdf=estimated_pdf)
        self.assertEqual(
            len(step_segments),
            1,
        )
        step_vertices = step_segments[0]
        numpy.testing.assert_allclose(
            step_vertices[0],
            [-0.5, numpy.log10(0.2)],
        )
        numpy.testing.assert_allclose(
            step_vertices[-1],
            [2.5, numpy.log10(0.3)],
        )

    def test_each_step_spans_its_bin_edges(
        self,
    ):
        estimated_pdf = estimate_distributions.EstimatedPDF(
            bin_centers=numpy.array([0.0, 1.0, 2.0]),
            densities=numpy.array([0.2, 0.5, 0.3]),
        )
        step_vertices = self._draw_step_segments(estimated_pdf=estimated_pdf)[0]
        for bin_index, log10_density in enumerate(estimated_pdf.log10_densities):
            vertex_is_on_step = numpy.isclose(step_vertices[:, 1], log10_density)
            step_x_values = step_vertices[vertex_is_on_step, 0]
            numpy.testing.assert_allclose(
                [step_x_values.min(), step_x_values.max()],
                estimated_pdf.bin_edges[bin_index:bin_index + 2],
            )

    def test_empty_bin_leaves_a_gap(
        self,
    ):
        estimated_pdf = estimate_distributions.EstimatedPDF(
            bin_centers=numpy.array([0.0, 1.0, 2.0, 3.0]),
            densities=numpy.array([0.4, 0.0, 0.3, 0.3]),
        )
        step_segments = self._draw_step_segments(estimated_pdf=estimated_pdf)
        self.assertEqual(
            len(step_segments),
            2,
        )
        for step_vertices in step_segments:
            self.assertTrue(numpy.all(numpy.isfinite(step_vertices)))

    def test_rejects_anything_but_an_estimated_pdf(
        self,
    ):
        _, panel = manage_figure.create_figure()
        with self.assertRaises(TypeError):
            plot_data.plot_pdf(
                panel=panel,
                estimated_pdf=numpy.array([0.2, 0.5, 0.3]),  # pyright: ignore[reportArgumentType]
            )


## } U-TEST
