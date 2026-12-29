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

## personal
from heimdall import bounds_types
from saga import manage_figure

## local
from jormi.ww_fields.uniform_grid.fields_2d import (
    domain_models as domain_models_2d,
)
from jormi.ww_fields.uniform_grid.fields_2d import (
    field_models as field_models_2d,
)
from jormi.ww_fields.uniform_grid.fields_2d import plot_fields
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models as domain_models_3d,
)
from jormi.ww_fields.uniform_grid.fields_3d import (
    field_models as field_models_3d,
)
from jormi.ww_fields.uniform_grid.fields_3d import slice_fields

##
## === CONSTANTS
##

## a different number of cells, length, and position along each axis
_DOMAIN_3D = domain_models_3d.UniformGridDomain_3D(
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
_DOMAIN_2D = domain_models_2d.UniformGridDomain_2D(
    periodicity=(False, False),
    resolution=(20, 30),
    domain_bounds=(
        bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=2.0,
        ),
        bounds_types.StrictlyIncreasingBounds(
            lower=-3.0,
            upper=0.0,
        ),
    ),
)

##
## === HELPERS
##


def _make_sfield_2d(
    *,
    sarray_2d: NDArray[numpy.float64],
    domain: domain_models_2d.UniformGridDomain_2D = _DOMAIN_2D,
) -> field_models_2d.ScalarField_2D:
    return field_models_2d.ScalarField_2D.from_2d_sarray(
        sarray_2d=sarray_2d,
        uniform_grid_domain_2d=domain,
        field_name="q",
        latex_label=r"\rho",
    )


##
## === TEST SUITE
##


class TestPlotFields_ScalarField(unittest.TestCase):

    def tearDown(
        self,
    ) -> None:
        mpl_pyplot.close("all")

    def test_slice_across_each_axis_keeps_its_bounds_and_labels(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=1)
        sarray_3d = random_generator.random(_DOMAIN_3D.resolution)
        sfield_3d = field_models_3d.ScalarField_3D.from_3d_sarray(
            sarray_3d=sarray_3d,
            uniform_grid_domain_3d=_DOMAIN_3D,
            field_name="q",
            latex_label=r"\rho",
        )
        for out_of_plane_axis, in_plane_axes in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
            with self.subTest(out_of_plane_axis=out_of_plane_axis):
                _, panel = manage_figure.create_figure()
                sfield_2d = slice_fields.slice_3d_sfield(
                    sfield_3d,
                    out_of_plane_axis=out_of_plane_axis,
                    slice_index=1,
                )
                plot_fields.plot_2d_sfield(sfield_2d, panel=panel)
                x_axis, y_axis = in_plane_axes
                x_bounds = _DOMAIN_3D.domain_bounds[x_axis]
                y_bounds = _DOMAIN_3D.domain_bounds[y_axis]
                image = panel.get_images()[0]
                self.assertEqual(
                    tuple(image.get_extent()),
                    (x_bounds.lower, x_bounds.upper, y_bounds.lower, y_bounds.upper),
                )
                expected_sarray_2d = numpy.take(sarray_3d, 1, axis=out_of_plane_axis)
                image_array = numpy.asarray(image.get_array())
                numpy.testing.assert_array_equal(image_array, expected_sarray_2d.T)
                self.assertEqual(panel.get_xlabel(), f"$x_{x_axis}$")
                self.assertEqual(panel.get_ylabel(), f"$x_{y_axis}$")

    def test_colorbar_is_labelled_by_the_field(
        self,
    ) -> None:
        figure, panel = manage_figure.create_figure()
        random_generator = numpy.random.default_rng(seed=1)
        sfield_2d = _make_sfield_2d(sarray_2d=random_generator.random(_DOMAIN_2D.resolution))
        plot_fields.plot_2d_sfield(sfield_2d, panel=panel)
        colorbar_panel = figure.axes[1]
        self.assertEqual(colorbar_panel.get_ylabel(), r"$\rho$")

    def test_colorbar_and_axis_labels_can_be_turned_off(
        self,
    ) -> None:
        figure, panel = manage_figure.create_figure()
        plot_fields.plot_2d_sfield(
            _make_sfield_2d(sarray_2d=numpy.ones(_DOMAIN_2D.resolution)),
            panel=panel,
            add_colorbar=False,
            label_axes=False,
        )
        self.assertEqual(len(figure.axes), 1)
        self.assertEqual(panel.get_xlabel(), "")
        self.assertEqual(panel.get_ylabel(), "")

    def test_shading_darkens_its_own_cell(
        self,
    ) -> None:
        shading_sarray_2d = numpy.ones(_DOMAIN_2D.resolution)
        shading_sarray_2d[3, 7] = 0.0
        _, panel = manage_figure.create_figure()
        plot_fields.plot_2d_sfield(
            _make_sfield_2d(sarray_2d=numpy.ones(_DOMAIN_2D.resolution)),
            panel=panel,
            shading_sfield_2d=_make_sfield_2d(sarray_2d=shading_sarray_2d),
        )
        image = panel.get_images()[0]
        image_array = numpy.asarray(image.get_array())
        brightness = numpy.sum(image_array[..., :3], axis=-1)
        darkest_cell = numpy.unravel_index(numpy.argmin(brightness), brightness.shape)
        self.assertEqual(darkest_cell, (7, 3))

    def test_shading_on_another_domain_is_refused(
        self,
    ) -> None:
        other_domain = domain_models_2d.UniformGridDomain_2D(
            periodicity=(True, True),
            resolution=_DOMAIN_2D.resolution,
            domain_bounds=_DOMAIN_2D.domain_bounds,
        )
        _, panel = manage_figure.create_figure()
        with self.assertRaisesRegex(ValueError, "does not match"):
            plot_fields.plot_2d_sfield(
                _make_sfield_2d(sarray_2d=numpy.ones(_DOMAIN_2D.resolution)),
                panel=panel,
                shading_sfield_2d=_make_sfield_2d(
                    sarray_2d=numpy.ones(_DOMAIN_2D.resolution),
                    domain=other_domain,
                ),
            )

    def test_contour_follows_the_field(
        self,
    ) -> None:
        x0_centers, _ = _DOMAIN_2D.cell_centers
        sarray_2d = numpy.repeat(x0_centers[:, numpy.newaxis], _DOMAIN_2D.resolution[1], axis=1)
        _, panel = manage_figure.create_figure()
        contour_set = plot_fields.plot_2d_sfield_contours(
            _make_sfield_2d(sarray_2d=sarray_2d),
            panel=panel,
            levels=numpy.array([0.7]),
        )
        contour_path = contour_set.get_paths()[0]
        contour_vertices = numpy.asarray(contour_path.vertices)
        numpy.testing.assert_allclose(contour_vertices[:, 0], 0.7)


class TestPlotFields_VectorField(unittest.TestCase):

    def tearDown(
        self,
    ) -> None:
        mpl_pyplot.close("all")

    def test_streamlines_follow_the_field(
        self,
    ) -> None:
        ## components of 2 along x_0 and 1 along x_1, so every line has a slope of one half
        varray_2d = numpy.ones((2, *_DOMAIN_2D.resolution))
        varray_2d[0] = 2.0
        vfield_2d = field_models_2d.VectorField_2D.from_2d_varray(
            varray_2d=varray_2d,
            uniform_grid_domain_2d=_DOMAIN_2D,
            field_name="b",
            latex_label="b",
        )
        _, panel = manage_figure.create_figure()
        streamlines = plot_fields.plot_2d_vfield_streamlines(vfield_2d, panel=panel)
        line_segments = [numpy.asarray(_line_segment) for _line_segment in streamlines.lines.get_segments()]
        offsets = numpy.array([_line_segment[-1] - _line_segment[0] for _line_segment in line_segments])
        offset_lengths = numpy.hypot(offsets[:, 0], offsets[:, 1])
        offsets = offsets[offset_lengths > 1e-8]
        self.assertGreater(len(offsets), 0)
        numpy.testing.assert_allclose(offsets[:, 1], 0.5 * offsets[:, 0], atol=1e-8)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
