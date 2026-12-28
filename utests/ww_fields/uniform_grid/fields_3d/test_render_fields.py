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

## personal
from heimdall import bounds_types
from hlidskjalf import create_camera_rays
from hlidskjalf.views import render_pictures

## local
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
    render_fields,
)
from jormi.ww_plots import color_palettes

##
## === CONSTANTS
##

## a different number of cells, length, and position along each axis
_DOMAIN = domain_models.UniformGridDomain_3D(
    periodicity=(False, False, False),
    resolution=(4, 6, 10),
    domain_bounds=(
        bounds_types.StrictlyIncreasingBounds(lower=0.0, upper=1.0),
        bounds_types.StrictlyIncreasingBounds(lower=-2.0, upper=0.0),
        bounds_types.StrictlyIncreasingBounds(lower=1.0, upper=5.0),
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
                    camera=render_fields.create_domain_camera(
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
        corners = numpy.array(
            [
                [_bounds.lower, _bounds.upper] for _bounds in _DOMAIN.domain_bounds
            ],
        )
        for num_pixels_x, num_pixels_z in [(80, 60), (60, 80)]:
            for azimuth in (0.0, 0.6, 2.0):
                camera = render_fields.create_domain_camera(
                    _DOMAIN,
                    num_pixels_x=num_pixels_x,
                    num_pixels_z=num_pixels_z,
                    azimuth=azimuth,
                )
                right, forward, up = create_camera_rays.compute_camera_axes(camera)
                camera_position = create_camera_rays.compute_camera_position(camera)
                half_height = math.tan(0.5 * camera.field_of_view)
                for sides in numpy.ndindex(2, 2, 2):
                    offset = corners[range(3), sides] - camera_position
                    depth = offset @ forward
                    self.assertLess(abs(offset @ up) / depth, half_height)
                    self.assertLess(abs(offset @ right) / depth, half_height * num_pixels_x / num_pixels_z)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
