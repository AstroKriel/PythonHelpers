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


## } U-TEST
