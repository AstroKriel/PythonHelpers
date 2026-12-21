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

from matplotlib import colors as mpl_colors
from matplotlib import image as mpl_image
from matplotlib import legend as mpl_legend
from matplotlib import lines as mpl_lines
from matplotlib import patches as mpl_patches
from matplotlib import pyplot as mpl_pyplot

## local
from jormi.ww_plots import _layout_figure, annotate_panel, manage_figure, style_figure
from jormi.ww_types import box_positions

##
## === TESTS
##


class TestAddCustomLegend(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def test_returns_the_legend_it_adds_to_the_panel(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
            panel_aspect_ratio=1.5,
        )
        panel = panel_grid[0, 0]
        legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o", None],
            labels=["marker", "text alone"],
            colors=["black", "red"],
        )
        self.assertIsInstance(legend, mpl_legend.Legend)
        self.assertIn(legend, panel.artists)
        self.assertEqual(
            [_text.get_text() for _text in legend.get_texts()],
            ["marker", "text alone"],
        )

    def test_open_markers_are_hollow_and_edged_in_their_colour(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        legend = annotate_panel.add_custom_legend(
            panel=panel_grid[0, 0],
            artists=["o"],
            labels=["open"],
            colors=["red"],
            markers_are_open=True,
        )
        handle = legend.legend_handles[0]
        assert isinstance(handle, mpl_lines.Line2D)
        self.assertEqual(handle.get_markerfacecolor(), "none")
        self.assertEqual(handle.get_markeredgecolor(), "red")

    def test_marker_only_legend_narrows_the_swatch_column_to_one_marker(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        panel = panel_grid[0, 0]
        marker_legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o", "D"],
            labels=["circle", "diamond"],
            colors=["red", "blue"],
            marker_size_pt=4.0,
            text_size_pt=8.0,
        )
        line_legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o", "--"],
            labels=["circle", "dashed"],
            colors=["red", "blue"],
            marker_size_pt=4.0,
            text_size_pt=8.0,
        )
        self.assertAlmostEqual(marker_legend.handlelength, 0.5)
        self.assertGreater(line_legend.handlelength, marker_legend.handlelength)

    def test_column_gap_defaults_to_the_style_and_can_be_set(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        panel = panel_grid[0, 0]
        style_legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o", "D"],
            labels=["circle", "diamond"],
            colors=["red", "blue"],
            num_legend_columns=2,
        )
        set_legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=["o", "D"],
            labels=["circle", "diamond"],
            colors=["red", "blue"],
            num_legend_columns=2,
            entry_col_gap_em=0.5,
        )
        self.assertAlmostEqual(
            style_legend.columnspacing,
            style_figure.get_figure_params().legend_params.entry_col_gap_em,
        )
        self.assertAlmostEqual(set_legend.columnspacing, 0.5)

    def test_edge_gap_defaults_to_the_style_and_can_be_set(
        self,
    ):
        _, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=1,
        )
        panel = panel_grid[0, 0]
        style_legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=["-"],
            labels=["line"],
            colors=["red"],
        )
        set_legend = annotate_panel.add_custom_legend(
            panel=panel,
            artists=["-"],
            labels=["line"],
            colors=["red"],
            edge_gap_em=0.2,
        )
        self.assertAlmostEqual(
            style_legend.borderaxespad,
            style_figure.get_figure_params().legend_params.edge_gap_em,
        )
        self.assertAlmostEqual(set_legend.borderaxespad, 0.2)


class TestComputeEdgeFadeAlphas(unittest.TestCase):

    def test_alpha_is_zero_at_the_edge_and_peaks_inside(
        self,
    ):
        alphas = annotate_panel._compute_edge_fade_alphas(
            width_px=60,
            height_px=20,
            edge_fade_px=5.0,
            alpha=0.5,
        )
        ## the edge row samples half a pixel in, a tenth of the way up the 5 pixel ramp
        self.assertAlmostEqual(
            float(alphas[0, 30]),
            0.5 * 0.5 / 5.0,
        )
        self.assertLess(
            float(alphas[0, 0]),
            float(alphas[0, 30]),
        )
        self.assertAlmostEqual(
            float(alphas[10, 30]),
            0.5,
        )

    def test_edge_fade_is_the_same_in_pixels_for_any_box_size(
        self,
    ):
        small_alphas = annotate_panel._compute_edge_fade_alphas(
            width_px=40,
            height_px=20,
            edge_fade_px=5.0,
            alpha=1.0,
        )
        large_alphas = annotate_panel._compute_edge_fade_alphas(
            width_px=40,
            height_px=200,
            edge_fade_px=5.0,
            alpha=1.0,
        )
        small_ramp = small_alphas[:6, 20]
        large_ramp = large_alphas[:6, 20]
        numpy.testing.assert_allclose(
            small_ramp,
            large_ramp,
        )


class TestAddText_FadedBox(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def _add_faded_text(
        self,
        panel: manage_figure.Panel,
    ) -> None:
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.05,
            y_pos_fraction=0.95,
            label="annotation",
            x_alignment=box_positions.Positions.Side.Left,
            y_alignment=box_positions.Positions.Side.Top,
            box_alpha=0.5,
            box_edge_fade_em=0.3,
        )

    def test_box_sits_behind_its_text(
        self,
    ):
        _, panel = manage_figure.create_figure()
        self._add_faded_text(panel)
        faded_boxes = [_artist for _artist in panel.artists if isinstance(_artist, mpl_image.BboxImage)]
        self.assertEqual(
            len(faded_boxes),
            1,
        )
        self.assertLess(
            faded_boxes[0].get_zorder(),
            panel.texts[0].get_zorder(),
        )

    def test_axis_limits_still_follow_the_data(
        self,
    ):
        _, panel = manage_figure.create_figure()
        self._add_faded_text(panel)
        panel.plot(
            [0.0, 10.0],
            [0.0, 50.0],
        )
        _, x_max = panel.get_xlim()
        _, y_max = panel.get_ylim()
        self.assertGreaterEqual(
            x_max,
            10.0,
        )
        self.assertGreaterEqual(
            y_max,
            50.0,
        )

    def test_box_covers_its_text_after_the_figure_is_refitted(
        self,
    ):
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        panel = panel_grid[0, 0]
        self._add_faded_text(panel)
        _layout_figure.fit_figure_to_content(figure=figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
        faded_box = [_artist for _artist in panel.artists if isinstance(_artist, mpl_image.BboxImage)][0]
        box_extent = faded_box.get_window_extent(renderer)
        text_extent = panel.texts[0].get_window_extent(renderer)
        self.assertLessEqual(
            box_extent.x0,
            text_extent.x0,
        )
        self.assertLessEqual(
            box_extent.y0,
            text_extent.y0,
        )
        self.assertGreaterEqual(
            box_extent.x1,
            text_extent.x1,
        )
        self.assertGreaterEqual(
            box_extent.y1,
            text_extent.y1,
        )

    def test_figure_with_a_faded_box_saves(
        self,
    ):
        figure, panel = manage_figure.create_figure()
        self._add_faded_text(panel)
        with tempfile.TemporaryDirectory() as temp_dir:
            figure_path = Path(temp_dir) / "figure.png"
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=figure_path,
                verbose=False,
            )
            self.assertTrue(figure_path.is_file())

    def test_faded_box_on_rotated_text_raises(
        self,
    ):
        _, panel = manage_figure.create_figure()
        with self.assertRaises(ValueError):
            annotate_panel.add_text(
                panel=panel,
                x_pos_fraction=0.5,
                y_pos_fraction=0.5,
                label="rotated",
                box_alpha=0.5,
                box_edge_fade_em=0.3,
                rotate_deg=90.0,
            )

    def test_solid_box_keeps_the_text_bbox(
        self,
    ):
        _, panel = manage_figure.create_figure()
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.5,
            label="solid",
            box_alpha=0.5,
        )
        self.assertIsNotNone(panel.texts[0].get_bbox_patch())
        self.assertEqual(
            len(panel.artists),
            0,
        )


class TestAddBox(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def test_zero_fade_draws_a_solid_rectangle(
        self,
    ):
        _, panel = manage_figure.create_figure()
        box = annotate_panel.add_box(
            panel=panel,
            bounds_fraction=(0.1, 0.1, 0.5, 0.3),
        )
        self.assertIsInstance(box, mpl_patches.Rectangle)

    def test_positive_fade_draws_a_faded_image(
        self,
    ):
        _, panel = manage_figure.create_figure()
        box = annotate_panel.add_box(
            panel=panel,
            bounds_fraction=(0.1, 0.1, 0.5, 0.3),
            edge_fade_em=0.5,
        )
        self.assertIsInstance(box, mpl_image.BboxImage)

    def test_axis_limits_still_follow_the_data(
        self,
    ):
        _, panel = manage_figure.create_figure()
        annotate_panel.add_box(
            panel=panel,
            bounds_fraction=(0.1, 0.1, 0.5, 0.3),
            edge_fade_em=0.5,
        )
        panel.plot(
            [0.0, 10.0],
            [0.0, 50.0],
        )
        _, y_max = panel.get_ylim()
        self.assertGreaterEqual(
            y_max,
            50.0,
        )

    def test_zorder_sets_where_the_box_is_drawn(
        self,
    ):
        _, panel = manage_figure.create_figure()
        default_box = annotate_panel.add_box(
            panel=panel,
            bounds_fraction=(0.1, 0.1, 0.5, 0.3),
            edge_fade_em=0.5,
        )
        background_box = annotate_panel.add_box(
            panel=panel,
            bounds_fraction=(0.1, 0.1, 0.5, 0.3),
            zorder=0.5,
        )
        self.assertEqual(
            default_box.get_zorder(),
            2.9,
        )
        self.assertEqual(
            background_box.get_zorder(),
            0.5,
        )

    def test_nonpositive_size_raises(
        self,
    ):
        _, panel = manage_figure.create_figure()
        with self.assertRaises(ValueError):
            annotate_panel.add_box(
                panel=panel,
                bounds_fraction=(0.1, 0.1, 0.0, 0.3),
            )

    def test_negative_edge_fade_raises(
        self,
    ):
        _, panel = manage_figure.create_figure()
        with self.assertRaises(ValueError):
            annotate_panel.add_box(
                panel=panel,
                bounds_fraction=(0.1, 0.1, 0.5, 0.3),
                edge_fade_em=-0.5,
            )


class TestAddBoxAround(unittest.TestCase):

    def tearDown(
        self,
    ):
        mpl_pyplot.close("all")

    def test_zero_fade_draws_an_outlined_box(
        self,
    ):
        _, panel = manage_figure.create_figure()
        text = panel.text(
            0.5,
            0.5,
            "some label",
        )
        box = annotate_panel.add_box_around(
            panel=panel,
            artist=text,
        )
        if not isinstance(box, mpl_patches.FancyBboxPatch):
            self.fail(f"expected an outlined patch; got {type(box).__name__}")
        foreground_color = style_figure.get_figure_params().theme_params.foreground_color
        self.assertEqual(
            mpl_colors.to_rgb(box.get_edgecolor()),
            mpl_colors.to_rgb(foreground_color),
        )

    def test_positive_fade_draws_a_faded_image(
        self,
    ):
        _, panel = manage_figure.create_figure()
        text = panel.text(
            0.5,
            0.5,
            "some label",
        )
        box = annotate_panel.add_box_around(
            panel=panel,
            artist=text,
            edge_fade_em=0.5,
        )
        self.assertIsInstance(box, mpl_image.BboxImage)

    def test_box_wraps_the_artist_with_padding(
        self,
    ):
        for edge_fade_em in (0.0, 0.5):
            with self.subTest(edge_fade_em=edge_fade_em):
                figure, panel = manage_figure.create_figure()
                text = panel.text(
                    0.5,
                    0.5,
                    "some label",
                    transform=panel.transAxes,
                )
                box = annotate_panel.add_box_around(
                    panel=panel,
                    artist=text,
                    padding_em=1.0,
                    edge_fade_em=edge_fade_em,
                )
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
                text_extent = text.get_window_extent(renderer)
                box_extent = box.get_window_extent(renderer)
                self.assertLess(box_extent.x0, text_extent.x0)
                self.assertLess(box_extent.y0, text_extent.y0)
                self.assertGreater(box_extent.x1, text_extent.x1)
                self.assertGreater(box_extent.y1, text_extent.y1)

    def test_box_follows_the_artist_when_it_moves(
        self,
    ):
        for edge_fade_em in (0.0, 0.5):
            with self.subTest(edge_fade_em=edge_fade_em):
                figure, panel = manage_figure.create_figure()
                text = panel.text(
                    0.2,
                    0.2,
                    "some label",
                    transform=panel.transAxes,
                )
                box = annotate_panel.add_box_around(
                    panel=panel,
                    artist=text,
                    edge_fade_em=edge_fade_em,
                )
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
                initial_x_min = box.get_window_extent(renderer).x0
                text.set_position((0.6, 0.2))
                figure.canvas.draw()
                moved_x_min = box.get_window_extent(renderer).x0
                self.assertGreater(moved_x_min, initial_x_min)

    def test_negative_padding_raises(
        self,
    ):
        _, panel = manage_figure.create_figure()
        text = panel.text(
            0.5,
            0.5,
            "some label",
        )
        with self.assertRaises(ValueError):
            annotate_panel.add_box_around(
                panel=panel,
                artist=text,
                padding_em=-0.5,
            )


## } U-TEST
