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

##
## === TEST SUITE
##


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
            data_format="ij",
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
