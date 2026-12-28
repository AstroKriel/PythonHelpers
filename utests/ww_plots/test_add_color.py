## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest

## third-party
from matplotlib import colorbar as mpl_colorbar
from matplotlib import image as mpl_image
from matplotlib import patches as mpl_patches
from matplotlib import pyplot as mpl_pyplot

## personal
from heimdall import bounds_types

## local
from jormi.ww_plots import add_color, manage_figure
from jormi.ww_types import box_positions

##
## === CONSTANTS
##

_UNIT_BOUNDS = bounds_types.IncreasingBounds(
    lower=0.0,
    upper=1.0,
)

##
## === HELPER FUNCTIONS
##


def make_panel_with_inset_colorbar(
    *,
    colorbar_corner: box_positions.Positions.PositionLike,
    corner_gaps_pt: tuple[float, float] | None = None,
) -> tuple[manage_figure.Panel, mpl_colorbar.Colorbar]:
    _, panel_grid = manage_figure.create_figure_grid(
        num_panel_rows=1,
        num_panel_cols=1,
        panel_aspect_ratio=1.5,
    )
    panel = panel_grid[0, 0]
    palette = add_color.make_palette(
        config=add_color.SequentialPaletteConfig(),
        value_bounds=_UNIT_BOUNDS,
    )
    colorbar = add_color.add_inset_colorbar(
        panel=panel,
        palette=palette,
        label="value",
        colorbar_corner=colorbar_corner,
        corner_gaps_pt=corner_gaps_pt,
    )
    return panel, colorbar


def get_box_artists(
    *,
    panel: manage_figure.Panel,
) -> list[mpl_image.BboxImage | mpl_patches.FancyBboxPatch]:
    """Return the background boxes drawn on `panel`, faded or outlined."""
    return [
        _artist
        for _artist in panel.get_children()
        if isinstance(_artist, (mpl_image.BboxImage, mpl_patches.FancyBboxPatch))
    ]


def get_bar_bounds_in_panel(
    *,
    panel: manage_figure.Panel,
    colorbar: mpl_colorbar.Colorbar,
) -> tuple[float, float, float, float]:
    """Return the drawn bar's (x_min, y_min, x_max, y_max) as fractions of the drawn panel."""
    renderer = panel.figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
    panel_box = panel.get_window_extent(renderer)
    bar_box = colorbar.ax.get_window_extent(renderer)
    return (
        (bar_box.x0 - panel_box.x0) / panel_box.width,
        (bar_box.y0 - panel_box.y0) / panel_box.height,
        (bar_box.x1 - panel_box.x0) / panel_box.width,
        (bar_box.y1 - panel_box.y0) / panel_box.height,
    )


##
## === TEST SUITE
##


class TestCreateContinuousPaletteConfig(unittest.TestCase):

    def test_no_pivot_value_gives_sequential_config(
        self,
    ):
        config = add_color.create_continuous_palette_config(
            pivot_value=None,
            value_bounds=_UNIT_BOUNDS,
        )
        self.assertIsInstance(config, add_color.SequentialPaletteConfig)

    def test_pivot_value_gives_diverging_config_centred_there(
        self,
    ):
        config = add_color.create_continuous_palette_config(
            pivot_value=1.0,
            value_bounds=bounds_types.IncreasingBounds(
                lower=0.0,
                upper=2.0,
            ),
        )
        self.assertIsInstance(config, add_color.DivergingPaletteConfig)
        assert isinstance(config, add_color.DivergingPaletteConfig)
        self.assertEqual(config.mid_value, 1.0)

    def test_zero_pivot_value_still_gives_diverging_config(
        self,
    ):
        ## `0.0` is falsy but must not be treated the same as `None`
        config = add_color.create_continuous_palette_config(
            pivot_value=0.0,
            value_bounds=bounds_types.IncreasingBounds(
                lower=-1.0,
                upper=1.0,
            ),
        )
        self.assertIsInstance(config, add_color.DivergingPaletteConfig)
        assert isinstance(config, add_color.DivergingPaletteConfig)
        self.assertEqual(config.mid_value, 0.0)

    def test_one_sided_value_bounds_fall_back_to_sequential(
        self,
    ):
        ## a signed quantity can still have an instance that comes out one-sided; a diverging
        ## palette cannot render bounds that miss its own pivot
        config = add_color.create_continuous_palette_config(
            pivot_value=0.0,
            value_bounds=bounds_types.IncreasingBounds(
                lower=-6.4e-4,
                upper=-2.96e-9,
            ),
        )
        self.assertIsInstance(config, add_color.SequentialPaletteConfig)

    def test_flat_value_bounds_fall_back_to_sequential(
        self,
    ):
        ## a uniform initial condition (eg. density = 1.0 everywhere) gives zero-width
        ## bounds; nothing can straddle them, so this must fall back rather than raise
        config = add_color.create_continuous_palette_config(
            pivot_value=0.0,
            value_bounds=bounds_types.IncreasingBounds(
                lower=1.0,
                upper=1.0,
            ),
        )
        self.assertIsInstance(config, add_color.SequentialPaletteConfig)

    def test_custom_palette_names_are_used(
        self,
    ):
        config = add_color.create_continuous_palette_config(
            pivot_value=None,
            value_bounds=_UNIT_BOUNDS,
            sequential_palette_name="custom-sequential",
        )
        self.assertIsInstance(config, add_color.SequentialPaletteConfig)
        assert isinstance(config, add_color.SequentialPaletteConfig)
        self.assertEqual(config.palette_name, "custom-sequential")


class TestAddInsetColorbar(unittest.TestCase):

    def tearDown(
        self,
    ) -> None:
        mpl_pyplot.close("all")

    def test_top_left_bar_sits_in_top_left_of_panel(
        self,
    ):
        panel, colorbar = make_panel_with_inset_colorbar(
            colorbar_corner=box_positions.Positions.Corner.TopLeft
        )
        x_min, y_min, x_max, y_max = get_bar_bounds_in_panel(
            panel=panel,
            colorbar=colorbar,
        )
        self.assertGreater(x_min, 0.0)
        self.assertLess(x_max, 0.5)
        self.assertLess(y_max, 1.0)
        self.assertGreater(y_min, 0.5)

    def test_bottom_right_bar_sits_in_bottom_right_of_panel(
        self,
    ):
        panel, colorbar = make_panel_with_inset_colorbar(
            colorbar_corner=box_positions.Positions.Corner.BottomRight
        )
        x_min, y_min, x_max, y_max = get_bar_bounds_in_panel(
            panel=panel,
            colorbar=colorbar,
        )
        self.assertGreater(x_min, 0.5)
        self.assertLess(x_max, 1.0)
        self.assertGreater(y_min, 0.0)
        self.assertLess(y_max, 0.5)

    def test_ticks_and_label_face_into_the_panel(
        self,
    ):
        _, top_colorbar = make_panel_with_inset_colorbar(
            colorbar_corner=box_positions.Positions.Corner.TopLeft
        )
        _, bottom_colorbar = make_panel_with_inset_colorbar(
            colorbar_corner=box_positions.Positions.Corner.BottomLeft
        )
        self.assertEqual(top_colorbar.ax.xaxis.get_label_position(), "bottom")
        self.assertEqual(top_colorbar.ax.xaxis.get_ticks_position(), "bottom")
        self.assertEqual(bottom_colorbar.ax.xaxis.get_label_position(), "top")
        self.assertEqual(bottom_colorbar.ax.xaxis.get_ticks_position(), "top")

    def test_bar_stays_inside_panel_after_figure_is_fitted_and_saved(
        self,
    ):
        panel, colorbar = make_panel_with_inset_colorbar(
            colorbar_corner=box_positions.Positions.Corner.TopRight
        )
        figure = manage_figure.get_figure(panels=[panel])
        with tempfile.TemporaryDirectory() as temp_dir:
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=pathlib.Path(temp_dir) / "inset-colorbar.png",
                verbose=False,
            )
        panel_box = panel.get_window_extent()
        bar_box = colorbar.ax.get_window_extent()
        self.assertGreaterEqual(bar_box.x0, panel_box.x0)
        self.assertLessEqual(bar_box.x1, panel_box.x1)
        self.assertGreaterEqual(bar_box.y0, panel_box.y0)
        self.assertLessEqual(bar_box.y1, panel_box.y1)

    def test_horizontal_gap_moves_bar_sideways_only(
        self,
    ):
        narrow_panel, narrow_colorbar = make_panel_with_inset_colorbar(
            colorbar_corner=box_positions.Positions.Corner.TopLeft,
            corner_gaps_pt=(5.0, 5.0),
        )
        wide_panel, wide_colorbar = make_panel_with_inset_colorbar(
            colorbar_corner=box_positions.Positions.Corner.TopLeft,
            corner_gaps_pt=(30.0, 5.0),
        )
        narrow_bounds = get_bar_bounds_in_panel(
            panel=narrow_panel,
            colorbar=narrow_colorbar,
        )
        wide_bounds = get_bar_bounds_in_panel(
            panel=wide_panel,
            colorbar=wide_colorbar,
        )
        self.assertGreater(wide_bounds[0], narrow_bounds[0])
        self.assertAlmostEqual(wide_bounds[1], narrow_bounds[1])
        self.assertAlmostEqual(wide_bounds[3], narrow_bounds[3])

    def test_rejects_a_side_instead_of_a_corner(
        self,
    ):
        with self.assertRaises(ValueError):
            make_panel_with_inset_colorbar(colorbar_corner=box_positions.Positions.Side.Top)

    def test_rejects_length_fraction_above_one(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
            panel_aspect_ratio=1.5,
        )
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(),
            value_bounds=_UNIT_BOUNDS,
        )
        with self.assertRaises(ValueError):
            add_color.add_inset_colorbar(
                panel=panel_grid[0, 0],
                palette=palette,
                colorbar_length_fraction=1.2,
            )

    def test_no_box_is_drawn_by_default(
        self,
    ):
        panel, _ = make_panel_with_inset_colorbar(colorbar_corner=box_positions.Positions.Corner.BottomRight)
        box_artists = get_box_artists(panel=panel)
        self.assertEqual(
            len(box_artists),
            0,
        )

    def test_box_covers_the_bar_ticks_and_label(
        self,
    ):
        for box_edge_fade_em in (0.0, 0.3):
            with self.subTest(box_edge_fade_em=box_edge_fade_em):
                _, panel_grid = manage_figure.create_figure_grid(
                    num_panel_rows=1,
                    num_panel_cols=1,
                    panel_aspect_ratio=1.5,
                )
                panel = panel_grid[0, 0]
                palette = add_color.make_palette(
                    config=add_color.SequentialPaletteConfig(),
                    value_bounds=_UNIT_BOUNDS,
                )
                colorbar = add_color.add_inset_colorbar(
                    panel=panel,
                    palette=palette,
                    label="value",
                    colorbar_corner=box_positions.Positions.Corner.BottomRight,
                    box_alpha=0.7,
                    box_edge_fade_em=box_edge_fade_em,
                )
                box_artists = get_box_artists(panel=panel)
                self.assertEqual(
                    len(box_artists),
                    1,
                )
                panel.figure.canvas.draw()
                renderer = panel.figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
                bar_extent = colorbar.ax.get_window_extent(renderer)
                tick_label_extents = [
                    _tick_label.get_window_extent(renderer)
                    for _tick_label in colorbar.ax.get_xticklabels()
                    if _tick_label.get_text()
                ]
                label_extent = colorbar.ax.xaxis.label.get_window_extent(renderer)
                box_extent = box_artists[0].get_window_extent(renderer)
                for covered_extent in [bar_extent, label_extent, *tick_label_extents]:
                    self.assertLessEqual(box_extent.x0, covered_extent.x0)
                    self.assertLessEqual(box_extent.y0, covered_extent.y0)
                    self.assertGreaterEqual(box_extent.x1, covered_extent.x1)
                    self.assertGreaterEqual(box_extent.y1, covered_extent.y1)


class TestAddColorbarAlignment(unittest.TestCase):

    def tearDown(
        self,
    ) -> None:
        mpl_pyplot.close("all")

    def add_top_colorbar(
        self,
        *,
        panel: manage_figure.Panel,
        colorbar_alignment: box_positions.Positions.PositionLike,
        colorbar_length_fraction: float = 0.45,
        colorbar_inner_gap_pt: float = 0.0,
    ) -> mpl_colorbar.Colorbar:
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(),
            value_bounds=_UNIT_BOUNDS,
        )
        return add_color.add_colorbar(
            panels=panel,
            palette=palette,
            colorbar_side=box_positions.Positions.Side.Top,
            colorbar_length_fraction=colorbar_length_fraction,
            colorbar_alignment=colorbar_alignment,
            colorbar_inner_gap_pt=colorbar_inner_gap_pt,
        )

    def test_inner_gap_between_two_half_bars_holds_after_saving(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        panel = panel_grid[0, 0]
        left_colorbar = self.add_top_colorbar(
            panel=panel,
            colorbar_alignment=box_positions.Positions.Side.Left,
            colorbar_length_fraction=0.5,
            colorbar_inner_gap_pt=4.0,
        )
        right_colorbar = self.add_top_colorbar(
            panel=panel,
            colorbar_alignment=box_positions.Positions.Side.Right,
            colorbar_length_fraction=0.5,
            colorbar_inner_gap_pt=4.0,
        )
        figure = manage_figure.get_figure(panels=[panel])
        with tempfile.TemporaryDirectory() as temp_dir:
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=pathlib.Path(temp_dir) / "inner-gap-colorbars.png",
                verbose=False,
            )
        figure_width_pt = figure.get_size_inches()[0] * 72.0
        panel_box = panel.get_position()
        left_box = left_colorbar.ax.get_position()
        right_box = right_colorbar.ax.get_position()
        self.assertAlmostEqual(
            (right_box.x0 - left_box.x1) * figure_width_pt,
            4.0,
            places=3,
        )
        self.assertAlmostEqual(
            left_box.x0,
            panel_box.x0,
            places=6,
        )
        self.assertAlmostEqual(
            right_box.x1,
            panel_box.x1,
            places=6,
        )

    def test_inner_gap_between_two_half_bars_on_the_right_holds_after_saving(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        panel = panel_grid[0, 0]
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(),
            value_bounds=_UNIT_BOUNDS,
        )
        lower_colorbar = add_color.add_colorbar(
            panels=panel,
            palette=palette,
            colorbar_side=box_positions.Positions.Side.Right,
            colorbar_length_fraction=0.5,
            colorbar_alignment=box_positions.Positions.Side.Bottom,
            colorbar_inner_gap_pt=4.0,
        )
        upper_colorbar = add_color.add_colorbar(
            panels=panel,
            palette=palette,
            colorbar_side=box_positions.Positions.Side.Right,
            colorbar_length_fraction=0.5,
            colorbar_alignment=box_positions.Positions.Side.Top,
            colorbar_inner_gap_pt=4.0,
        )
        figure = manage_figure.get_figure(panels=[panel])
        with tempfile.TemporaryDirectory() as temp_dir:
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=pathlib.Path(temp_dir) / "inner-gap-right-colorbars.png",
                verbose=False,
            )
        figure_height_pt = figure.get_size_inches()[1] * 72.0
        panel_box = panel.get_position()
        lower_box = lower_colorbar.ax.get_position()
        upper_box = upper_colorbar.ax.get_position()
        self.assertAlmostEqual(
            (upper_box.y0 - lower_box.y1) * figure_height_pt,
            4.0,
            places=3,
        )
        self.assertAlmostEqual(
            lower_box.y0,
            panel_box.y0,
            places=6,
        )
        self.assertAlmostEqual(
            upper_box.y1,
            panel_box.y1,
            places=6,
        )

    def test_rejects_an_inner_gap_on_a_centred_bar(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        with self.assertRaises(ValueError):
            self.add_top_colorbar(
                panel=panel_grid[0, 0],
                colorbar_alignment=box_positions.Positions.Center.Center,
                colorbar_inner_gap_pt=4.0,
            )

    def test_rejects_an_inner_gap_longer_than_the_bar(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        with self.assertRaises(ValueError):
            self.add_top_colorbar(
                panel=panel_grid[0, 0],
                colorbar_alignment=box_positions.Positions.Side.Left,
                colorbar_length_fraction=0.01,
                colorbar_inner_gap_pt=100.0,
            )

    def test_two_shortened_bars_share_the_top_edge_after_saving(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        panel = panel_grid[0, 0]
        left_colorbar = self.add_top_colorbar(
            panel=panel,
            colorbar_alignment=box_positions.Positions.Side.Left,
        )
        right_colorbar = self.add_top_colorbar(
            panel=panel,
            colorbar_alignment=box_positions.Positions.Side.Right,
        )
        figure = manage_figure.get_figure(panels=[panel])
        with tempfile.TemporaryDirectory() as temp_dir:
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=pathlib.Path(temp_dir) / "aligned-colorbars.png",
                verbose=False,
            )
        panel_box = panel.get_position()
        left_box = left_colorbar.ax.get_position()
        right_box = right_colorbar.ax.get_position()
        left_x_min = (left_box.x0 - panel_box.x0) / panel_box.width
        left_x_max = (left_box.x1 - panel_box.x0) / panel_box.width
        right_x_min = (right_box.x0 - panel_box.x0) / panel_box.width
        right_x_max = (right_box.x1 - panel_box.x0) / panel_box.width
        self.assertAlmostEqual(
            left_x_min,
            0.0,
            places=2,
        )
        self.assertAlmostEqual(
            left_x_max,
            0.45,
            places=2,
        )
        self.assertAlmostEqual(
            right_x_min,
            0.55,
            places=2,
        )
        self.assertAlmostEqual(
            right_x_max,
            1.0,
            places=2,
        )

    def test_default_alignment_centres_the_bar(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        panel = panel_grid[0, 0]
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(),
            value_bounds=_UNIT_BOUNDS,
        )
        colorbar = add_color.add_colorbar(
            panels=panel,
            palette=palette,
            colorbar_side=box_positions.Positions.Side.Top,
            colorbar_length_fraction=0.45,
        )
        x_min, _, x_max, _ = get_bar_bounds_in_panel(
            panel=panel,
            colorbar=colorbar,
        )
        self.assertAlmostEqual(
            x_min,
            0.275,
            places=2,
        )
        self.assertAlmostEqual(
            x_max,
            0.725,
            places=2,
        )

    def test_rejects_an_alignment_across_the_edge(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        with self.assertRaises(ValueError):
            self.add_top_colorbar(
                panel=panel_grid[0, 0],
                colorbar_alignment=box_positions.Positions.Side.Top,
            )


## } U-TEST
