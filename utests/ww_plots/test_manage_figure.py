## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import tempfile
import unittest
from pathlib import Path

## third-party
import numpy

from matplotlib import pyplot as mpl_pyplot

## local
from jormi.ww_plots import manage_figure

##
## === TEST SUITE
##


class TestSaveAndCloseFigure_Closing(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def test_figure_is_closed_after_saving(
        self,
    ):
        figure, _ = manage_figure.create_figure()
        with tempfile.TemporaryDirectory() as temp_dir:
            figure_path = Path(temp_dir) / "figure.png"
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=figure_path,
                verbose=False,
            )
            self.assertTrue(figure_path.is_file())
        self.assertNotIn(
            figure.number,
            mpl_pyplot.get_fignums(),
        )

    def test_missing_directory_raises_and_closes_figure(
        self,
    ):
        figure, _ = manage_figure.create_figure()
        with tempfile.TemporaryDirectory() as temp_dir:
            figure_path = Path(temp_dir) / "missing" / "figure.png"
            with self.assertRaises(FileNotFoundError):
                manage_figure.save_and_close_figure(
                    figure=figure,
                    figure_path=figure_path,
                    verbose=False,
                )
        self.assertNotIn(
            figure.number,
            mpl_pyplot.get_fignums(),
        )


class TestGetFigure_Panels(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def test_panels_on_one_figure_return_it(
        self,
    ):
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=2,
        )
        self.assertIs(
            manage_figure.get_figure(panels=list(panel_grid.flatten())),
            figure,
        )

    def test_panels_on_two_figures_raise(
        self,
    ):
        _, panel_a = manage_figure.create_figure()
        _, panel_b = manage_figure.create_figure()
        with self.assertRaises(ValueError):
            manage_figure.get_figure(panels=[panel_a, panel_b])


class TestCreateFigure_PanelAspectRatio(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def test_infinite_panel_aspect_ratio_raises(
        self,
    ):
        with self.assertRaises(ValueError):
            manage_figure.create_figure(panel_aspect_ratio=numpy.inf)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
