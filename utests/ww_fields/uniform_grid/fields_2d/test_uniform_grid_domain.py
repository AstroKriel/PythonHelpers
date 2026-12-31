## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal
from heimdall import bounds_types

## local
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_2d import domain_models

##
## === CONSTANTS
##

_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)

##
## === TEST SUITES
##


class TestConstruction(unittest.TestCase):

    def test_constructs_valid_2d_domain(
        self,
    ):
        x1_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-2.0,
            upper=2.0,
        )
        uniform_grid_domain_2d = domain_models.UniformGridDomain_2D(
            periodicity=(True, False),
            resolution=(8, 4),
            domain_bounds=(_UNIT_BOUNDS, x1_bounds),
        )
        self.assertEqual(
            uniform_grid_domain_2d.num_sdims,
            2,
        )
        self.assertEqual(
            uniform_grid_domain_2d.periodicity,
            (True, False),
        )
        self.assertEqual(
            uniform_grid_domain_2d.resolution,
            (8, 4),
        )
        self.assertEqual(
            uniform_grid_domain_2d.domain_bounds,
            (_UNIT_BOUNDS, x1_bounds),
        )

    def test_rejects_num_sdims_argument(
        self,
    ):
        with self.assertRaises(TypeError):
            domain_models.UniformGridDomain_2D(
                num_sdims=2,  # pyright: ignore[reportCallIssue]
                periodicity=(True, False),
                resolution=(8, 4),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
            )

    def test_resolution_length_must_be_2(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            domain_models.UniformGridDomain_2D(
                periodicity=(True, False),
                resolution=(8, 4, 2),  # pyright: ignore[reportArgumentType]
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
            )

    def test_domain_bounds_length_must_be_2(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            domain_models.UniformGridDomain_2D(
                periodicity=(True, False),
                resolution=(8, 4),
                domain_bounds=(_UNIT_BOUNDS, ),  # pyright: ignore[reportArgumentType]
            )


class TestProperties(unittest.TestCase):

    def test_lengths_widths_area_total_area(
        self,
    ):
        uniform_grid_domain_2d = domain_models.UniformGridDomain_2D(
            periodicity=(True, True),
            resolution=(10, 4),
            domain_bounds=(
                bounds_types.StrictlyIncreasingBounds(
                    lower=0.0,
                    upper=2.0,
                ),
                bounds_types.StrictlyIncreasingBounds(
                    lower=-1.0,
                    upper=3.0,
                ),
            ),
        )
        self.assertEqual(
            uniform_grid_domain_2d.domain_lengths,
            (2.0, 4.0),
        )
        self.assertEqual(
            uniform_grid_domain_2d.cell_widths,
            (0.2, 1.0),
        )
        self.assertAlmostEqual(
            uniform_grid_domain_2d.cell_area,
            0.2 * 1.0,
        )
        self.assertAlmostEqual(
            uniform_grid_domain_2d.total_area,
            2.0 * 4.0,
        )

    def test_cell_centers_shapes_and_values(
        self,
    ):
        uniform_grid_domain_2d = domain_models.UniformGridDomain_2D(
            periodicity=(True, True),
            resolution=(4, 2),
            domain_bounds=(
                _UNIT_BOUNDS,
                bounds_types.StrictlyIncreasingBounds(
                    lower=0.0,
                    upper=2.0,
                ),
            ),
        )
        x0_centers, x1_centers = uniform_grid_domain_2d.cell_centers
        self.assertEqual(
            x0_centers.shape,
            (4, ),
        )
        self.assertEqual(
            x1_centers.shape,
            (2, ),
        )
        expected_x0 = numpy.array([0.125, 0.375, 0.625, 0.875])
        expected_x1 = numpy.array([0.5, 1.5])
        self.assertTrue(
            numpy.allclose(
                x0_centers,
                expected_x0,
            ),
        )
        self.assertTrue(
            numpy.allclose(
                x1_centers,
                expected_x1,
            ),
        )

    def test_cached_properties_return_same_object(
        self,
    ):
        uniform_grid_domain_2d = domain_models.UniformGridDomain_2D(
            periodicity=(True, True),
            resolution=(3, 3),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
        )
        self.assertIs(
            uniform_grid_domain_2d.cell_widths,
            uniform_grid_domain_2d.cell_widths,
        )
        self.assertIs(
            uniform_grid_domain_2d.domain_lengths,
            uniform_grid_domain_2d.domain_lengths,
        )
        self.assertIs(
            uniform_grid_domain_2d.cell_centers,
            uniform_grid_domain_2d.cell_centers,
        )


class TestSliced3D(unittest.TestCase):

    def test_constructs_and_normalises_axis_enum(
        self,
    ):
        uniform_grid_domain_2d = domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
            periodicity=(True, True),
            resolution=(8, 8),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
            out_of_plane_axis="X1",
            slice_index=3,
            slice_position=0.5,
        )
        self.assertIs(
            uniform_grid_domain_2d.out_of_plane_axis,
            cartesian_axes.CartesianAxis_3D.X1,
        )
        self.assertEqual(
            uniform_grid_domain_2d.out_of_plane_axis_index,
            1,
        )

    def test_accepts_int_and_enum_axis_inputs(
        self,
    ):
        uniform_grid_domain_from_int = domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
            periodicity=(True, True),
            resolution=(4, 4),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
            out_of_plane_axis=2,
            slice_index=0,
            slice_position=0.0,
        )
        self.assertIs(
            uniform_grid_domain_from_int.out_of_plane_axis,
            cartesian_axes.CartesianAxis_3D.X2,
        )
        self.assertEqual(
            uniform_grid_domain_from_int.out_of_plane_axis_index,
            2,
        )

        uniform_grid_domain_from_enum = domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
            periodicity=(True, True),
            resolution=(4, 4),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
            out_of_plane_axis=cartesian_axes.CartesianAxis_3D.X0,
            slice_index=1,
            slice_position=0.25,
        )
        self.assertIs(
            uniform_grid_domain_from_enum.out_of_plane_axis,
            cartesian_axes.CartesianAxis_3D.X0,
        )
        self.assertEqual(
            uniform_grid_domain_from_enum.out_of_plane_axis_index,
            0,
        )

    def test_rejects_invalid_axis(
        self,
    ):
        with self.assertRaises(ValueError):
            domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
                periodicity=(True, True),
                resolution=(4, 4),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
                out_of_plane_axis="x3",
                slice_index=0,
                slice_position=0.0,
            )

    def test_slice_index_must_be_non_negative(
        self,
    ):
        with self.assertRaises(ValueError):
            domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
                periodicity=(True, True),
                resolution=(4, 4),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
                out_of_plane_axis=0,
                slice_index=-1,
                slice_position=0.0,
            )

    def test_direct_init_rejects_negative_slice_index(
        self,
    ):
        with self.assertRaises(ValueError):
            domain_models.UniformGridDomain_2D_Sliced3D(
                periodicity=(True, True),
                resolution=(4, 4),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
                out_of_plane_axis=cartesian_axes.CartesianAxis_3D.X0,
                slice_index=-1,
                slice_position=0.0,
            )

    def test_slice_position_must_be_finite(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
                periodicity=(True, True),
                resolution=(4, 4),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
                out_of_plane_axis=0,
                slice_index=0,
                slice_position="a",  # pyright: ignore[reportArgumentType]
            )


class TestEnsureHelpers(unittest.TestCase):

    def test_ensure_2d_uniform_grid_domain_accepts_subtype(
        self,
    ):
        uniform_grid_domain_2d = domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
            periodicity=(True, True),
            resolution=(4, 4),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
            out_of_plane_axis=0,
            slice_index=0,
            slice_position=0.0,
        )
        domain_models.ensure_2d_uniform_grid_domain(uniform_grid_domain_2d=uniform_grid_domain_2d)

    def test_ensure_2d_uniform_grid_domain_sliced_from_3d_rejects_plain_2d(
        self,
    ):
        uniform_grid_domain_2d = domain_models.UniformGridDomain_2D(
            periodicity=(True, True),
            resolution=(4, 4),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
        )
        with self.assertRaises(TypeError):
            domain_models.ensure_2d_uniform_grid_domain_sliced_from_3d(
                uniform_grid_domain_2d=uniform_grid_domain_2d,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
