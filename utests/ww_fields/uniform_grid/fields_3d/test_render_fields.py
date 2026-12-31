## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

from typing import Any

## third-party
import numpy

from matplotlib import pyplot as mpl_pyplot

## personal
from heimdall import bounds_types
from hlidskjalf import create_camera_rays
from hlidskjalf.views import render_pictures
from saga import (
    add_color,
    color_palettes,
    manage_figure,
)

## local
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
    render_fields,
)

##
## === CONSTANTS
##

## a different number of cells, length, and position along each axis
_DOMAIN = domain_models.UniformGridDomain_3D(
    periodicity=(False, False, False),
    resolution=(4, 6, 10),
    domain_bounds=(
        bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=1.0,
        ),
        bounds_types.StrictlyIncreasingBounds(
            lower=-2.0,
            upper=0.0,
        ),
        bounds_types.StrictlyIncreasingBounds(
            lower=1.0,
            upper=5.0,
        ),
    ),
)
_PALETTE = color_palettes.SequentialPalette.from_name(
    value_bounds=bounds_types.IncreasingBounds(
        lower=0.0,
        upper=2.0,
    ),
)

##
## === HELPERS
##


def _make_sfield(
    sarray_3d: numpy.ndarray[Any, numpy.dtype[Any]],
    *,
    domain: domain_models.UniformGridDomain_3D = _DOMAIN,
) -> field_models.ScalarField_3D:
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=domain,
        field_name="q",
        latex_label="q",
    )


##
## === TEST SUITE
##


class TestRenderFields_Scene(unittest.TestCase):

    def test_domain_is_kept(
        self,
    ) -> None:
        scene = render_fields.create_3d_sfield_scene(
            _make_sfield(numpy.ones(_DOMAIN.resolution)),
            palette=_PALETTE,
        )
        self.assertEqual(scene.box.lower_corner, (0.0, -2.0, 1.0))
        self.assertEqual(scene.box.upper_corner, (1.0, 0.0, 5.0))
        numpy.testing.assert_allclose(scene.cell_widths, _DOMAIN.cell_widths)

    def test_subdomain_is_placed_inside_its_full_domain(
        self,
    ) -> None:
        subdomain = domain_models.Subdomain_3D(
            full_domain=_DOMAIN,
            cell_range=(slice(2, 4), slice(0, 6), slice(0, 5)),
        )
        scene = render_fields.create_3d_sfield_scene(
            _make_sfield(
                numpy.ones(subdomain.resolution),
                domain=subdomain,
            ),
            palette=_PALETTE,
        )
        numpy.testing.assert_allclose(scene.box.lower_corner, (0.5, -2.0, 1.0))
        numpy.testing.assert_allclose(scene.box.upper_corner, (1.0, 0.0, 3.0))

    def test_wireframe_can_be_changed_and_turned_off(
        self,
    ) -> None:
        sfield_3d = _make_sfield(numpy.ones(_DOMAIN.resolution))
        scene = render_fields.create_3d_sfield_scene(
            sfield_3d,
            palette=_PALETTE,
            wireframe_color=(1.0, 0.0, 0.0),
            line_width_fraction=0.01,
        )
        assert scene.wireframe is not None
        self.assertEqual(scene.wireframe.color, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(scene.wireframe.line_width, 0.01 * math.sqrt(1.0 + 4.0 + 16.0))
        scene = render_fields.create_3d_sfield_scene(
            sfield_3d,
            palette=_PALETTE,
            wireframe_color=None,
        )
        self.assertIsNone(scene.wireframe)

    def test_uniform_field_matches_beer_lambert(
        self,
    ) -> None:
        ## halfway up the palette, a linear ramp gives half of the largest optical depth
        scene = render_fields.create_3d_sfield_scene(
            _make_sfield(numpy.ones(_DOMAIN.resolution)),
            palette=_PALETTE,
            opacity_ramp=render_fields.OpacityRamp(
                max_optical_depth=1.0,
                exponent=1.0,
            ),
            wireframe_color=None,
        )
        ## along the shortest side
        ray_color = scene.compute_ray_colors(
            ray_origin=numpy.array([-1.0, -1.0, 3.0]),
            ray_directions=numpy.array([[1.0, 0.0, 0.0]]),
        )[0]
        transmittance = math.exp(-0.5)
        gas_color = numpy.array(_PALETTE.get_color(1.0))[:3]
        ## the colour table has 256 entries, so the middle falls between two of them
        numpy.testing.assert_allclose(
            ray_color,
            (1.0 - transmittance) * gas_color + transmittance,
            atol=0.01,
        )

    def test_look_does_not_depend_on_the_unit_of_length(
        self,
    ) -> None:
        sarray_3d = 2.0 * numpy.random.default_rng(1).random(_DOMAIN.resolution)
        pictures: list[numpy.ndarray[Any, numpy.dtype[Any]]] = []
        for unit in (1.0, 3e21):
            x0_bounds, x1_bounds, x2_bounds = [
                bounds_types.StrictlyIncreasingBounds(
                    lower=unit * _bounds.lower,
                    upper=unit * _bounds.upper,
                ) for _bounds in _DOMAIN.domain_bounds
            ]
            domain = domain_models.UniformGridDomain_3D(
                periodicity=_DOMAIN.periodicity,
                resolution=_DOMAIN.resolution,
                domain_bounds=(x0_bounds, x1_bounds, x2_bounds),
            )
            pictures.append(
                render_pictures.render_picture(
                    render_fields.create_3d_sfield_scene(
                        _make_sfield(sarray_3d, domain=domain),
                        palette=_PALETTE,
                    ),
                    orbital_camera=render_fields.create_domain_camera(
                        domain,
                        num_pixels_x=60,
                        num_pixels_z=80,
                    ),
                ),
            )
        ## round-off can move a ray across the edge of a line, or into the next step
        differs = numpy.any(numpy.abs(pictures[0] - pictures[1]) > 1e-6, axis=2)
        self.assertLess(float(numpy.mean(differs)), 0.01)

    def test_bad_inputs_are_rejected(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            render_fields.create_3d_sfield_scene(
                numpy.ones((4, 4, 4)),  # pyright: ignore[reportArgumentType]
                palette=_PALETTE,
            )
        sarray_3d = numpy.ones(_DOMAIN.resolution)
        sarray_3d[1, 2, 3] = numpy.nan
        with self.assertRaisesRegex(ValueError, "found 1 of 240, first nan"):
            render_fields.create_3d_sfield_scene(
                _make_sfield(sarray_3d),
                palette=_PALETTE,
            )
        with self.assertRaises(ValueError):
            render_fields.OpacityRamp(max_optical_depth=0.0)


class TestRenderFields_Camera(unittest.TestCase):

    def test_whole_domain_is_in_view(
        self,
    ) -> None:
        corners = numpy.array([[_bounds.lower, _bounds.upper] for _bounds in _DOMAIN.domain_bounds])
        for num_pixels_x, num_pixels_z in [(80, 60), (60, 80)]:
            for azimuth in (0.0, 0.6, 2.0):
                orbital_camera = render_fields.create_domain_camera(
                    _DOMAIN,
                    num_pixels_x=num_pixels_x,
                    num_pixels_z=num_pixels_z,
                    azimuth=azimuth,
                )
                right, forward, up = create_camera_rays.compute_camera_axes(orbital_camera)
                camera_position = create_camera_rays.compute_camera_position(orbital_camera)
                half_height = math.tan(0.5 * orbital_camera.field_of_view)
                for sides in numpy.ndindex(2, 2, 2):
                    offset = corners[range(3), sides] - camera_position
                    depth = offset @ forward
                    self.assertLess(abs(offset @ up) / depth, half_height)
                    self.assertLess(abs(offset @ right) / depth, half_height * num_pixels_x / num_pixels_z)


class TestRenderFields_Plot(unittest.TestCase):

    def tearDown(
        self,
    ) -> None:
        mpl_pyplot.close("all")

    def _make_random_sfield(
        self,
    ) -> field_models.ScalarField_3D:
        random_generator = numpy.random.default_rng(seed=1)
        sarray_3d = random_generator.random(_DOMAIN.resolution)
        return _make_sfield(sarray_3d)

    def test_colorbar_is_labelled_by_the_field_and_on_the_right(
        self,
    ) -> None:
        figure, panel = manage_figure.create_figure()
        render_fields.plot_3d_sfield(
            self._make_random_sfield(),
            panel=panel,
            num_pixels=20,
        )
        colorbar_panel = figure.axes[1]
        self.assertEqual(colorbar_panel.get_ylabel(), "$q$")
        self.assertGreaterEqual(colorbar_panel.get_position().x0, panel.get_position().x1)

    def test_colorbar_can_be_moved_and_turned_off(
        self,
    ) -> None:
        figure, panel = manage_figure.create_figure()
        render_fields.plot_3d_sfield(
            self._make_random_sfield(),
            panel=panel,
            colorbar_side="left",
            num_pixels=20,
        )
        colorbar_panel = figure.axes[1]
        self.assertLessEqual(colorbar_panel.get_position().x1, panel.get_position().x0)
        figure, panel = manage_figure.create_figure()
        render_fields.plot_3d_sfield(
            self._make_random_sfield(),
            panel=panel,
            add_colorbar=False,
            num_pixels=20,
        )
        self.assertEqual(len(figure.axes), 1)

    def test_palette_spans_the_field_or_the_given_bounds(
        self,
    ) -> None:
        sfield_3d = self._make_random_sfield()
        sarray_3d = field_models.extract_3d_sarray(sfield_3d)
        _, panel = manage_figure.create_figure()
        palette = render_fields.plot_3d_sfield(
            sfield_3d,
            panel=panel,
            num_pixels=20,
        )
        self.assertEqual(palette.value_bounds.lower, numpy.min(sarray_3d))
        self.assertEqual(palette.value_bounds.upper, numpy.max(sarray_3d))
        colorbar_bounds = bounds_types.IncreasingBounds(
            lower=0.2,
            upper=3.0,
        )
        _, panel = manage_figure.create_figure()
        palette = render_fields.plot_3d_sfield(
            sfield_3d,
            panel=panel,
            colorbar_bounds=colorbar_bounds,
            num_pixels=20,
        )
        self.assertEqual(palette.value_bounds, colorbar_bounds)

    def test_picture_fills_the_panel_the_right_way_up(
        self,
    ) -> None:
        ## only the upper half of the domain is opaque
        sarray_3d = numpy.zeros(_DOMAIN.resolution)
        sarray_3d[:, :, 5:] = 1.0
        _, panel = manage_figure.create_figure(panel_aspect_ratio=2.0)
        render_fields.plot_3d_sfield(
            _make_sfield(sarray_3d),
            panel=panel,
            elevation=0.0,
            num_pixels=60,
        )
        image = panel.get_images()[0]
        image_array = numpy.asarray(image.get_array())
        self.assertEqual(image_array.shape, (30, 60, 3))
        ## the first row is drawn at the bottom
        self.assertEqual(image.origin, "lower")
        mean_brightness_below = numpy.mean(image_array[:15])
        mean_brightness_above = numpy.mean(image_array[15:])
        self.assertLess(mean_brightness_above, mean_brightness_below)

    def test_undefined_colours_are_refused(
        self,
    ) -> None:
        _, panel = manage_figure.create_figure()
        with self.assertRaisesRegex(ValueError, "pass `colorbar_bounds`"):
            render_fields.plot_3d_sfield(
                _make_sfield(numpy.ones(_DOMAIN.resolution)),
                panel=panel,
            )
        with self.assertRaisesRegex(ValueError, "does not overlap"):
            render_fields.plot_3d_sfield(
                self._make_random_sfield(),
                panel=panel,
                colorbar_bounds=bounds_types.IncreasingBounds(
                    lower=2.0,
                    upper=3.0,
                ),
            )
        with self.assertRaisesRegex(TypeError, "palette_config"):
            render_fields.plot_3d_sfield(
                self._make_random_sfield(),
                panel=panel,
                palette_config=add_color.DivergingPaletteConfig(),  # pyright: ignore[reportArgumentType]
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
