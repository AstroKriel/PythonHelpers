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
from jormi.ww_fields.uniform_grid.fields_3d import domain_models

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

    def test_constructs_valid_3d_domain(
        self,
    ):
        domain_bounds = (
            _UNIT_BOUNDS,
            bounds_types.StrictlyIncreasingBounds(
                lower=-2.0,
                upper=2.0,
            ),
            bounds_types.StrictlyIncreasingBounds(
                lower=10.0,
                upper=12.0,
            ),
        )
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=(True, True, False),
            resolution=(8, 4, 2),
            domain_bounds=domain_bounds,
        )
        self.assertEqual(
            uniform_grid_domain_3d.num_sdims,
            3,
        )
        self.assertEqual(
            uniform_grid_domain_3d.periodicity,
            (True, True, False),
        )
        self.assertEqual(
            uniform_grid_domain_3d.resolution,
            (8, 4, 2),
        )
        self.assertEqual(
            uniform_grid_domain_3d.domain_bounds,
            domain_bounds,
        )

    def test_rejects_num_sdims_argument(
        self,
    ):
        with self.assertRaises(TypeError):
            domain_models.UniformGridDomain_3D(
                num_sdims=3, # pyright: ignore[reportCallIssue]
                periodicity=(True, False, True),
                resolution=(8, 4),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
            )

    def test_resolution_length_must_be_3(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            domain_models.UniformGridDomain_3D(
                periodicity=(True, True, True),
                resolution=(8, 4), # pyright: ignore[reportArgumentType]
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
            )

    def test_domain_bounds_length_must_be_3(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            domain_models.UniformGridDomain_3D(
                periodicity=(True, True, True),
                resolution=(8, 4, 2),
                domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),  # pyright: ignore[reportArgumentType]
            )


class TestProperties(unittest.TestCase):

    def test_lengths_widths_volume_total_volume(
        self,
    ):
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            resolution=(10, 4, 2),
            domain_bounds=(
                bounds_types.StrictlyIncreasingBounds(
                    lower=0.0,
                    upper=2.0,
                ),
                bounds_types.StrictlyIncreasingBounds(
                    lower=-1.0,
                    upper=3.0,
                ),
                _UNIT_BOUNDS,
            ),
        )
        self.assertEqual(
            uniform_grid_domain_3d.domain_lengths,
            (2.0, 4.0, 1.0),
        )
        self.assertEqual(
            uniform_grid_domain_3d.cell_widths,
            (0.2, 1.0, 0.5),
        )
        self.assertAlmostEqual(
            uniform_grid_domain_3d.cell_volume,
            0.2 * 1.0 * 0.5,
        )
        self.assertAlmostEqual(
            uniform_grid_domain_3d.total_volume,
            2.0 * 4.0 * 1.0,
        )
        self.assertEqual(
            uniform_grid_domain_3d.num_cells,
            10 * 4 * 2,
        )

    def test_cell_centers_shapes_and_values(
        self,
    ):
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            resolution=(4, 2, 2),
            domain_bounds=(
                _UNIT_BOUNDS,
                bounds_types.StrictlyIncreasingBounds(
                    lower=0.0,
                    upper=2.0,
                ),
                bounds_types.StrictlyIncreasingBounds(
                    lower=-1.0,
                    upper=1.0,
                ),
            ),
        )
        x0_centers, x1_centers, x2_centers = uniform_grid_domain_3d.cell_centers
        self.assertEqual(
            x0_centers.shape,
            (4, ),
        )
        self.assertEqual(
            x1_centers.shape,
            (2, ),
        )
        self.assertEqual(
            x2_centers.shape,
            (2, ),
        )
        expected_x0 = numpy.array([0.125, 0.375, 0.625, 0.875])
        expected_x1 = numpy.array([0.5, 1.5])
        expected_x2 = numpy.array([-0.5, 0.5])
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
        self.assertTrue(
            numpy.allclose(
                x2_centers,
                expected_x2,
            ),
        )

    def test_cached_properties_return_same_object(
        self,
    ):
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            resolution=(3, 3, 3),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
        )
        self.assertIs(
            uniform_grid_domain_3d.cell_widths,
            uniform_grid_domain_3d.cell_widths,
        )
        self.assertIs(
            uniform_grid_domain_3d.domain_lengths,
            uniform_grid_domain_3d.domain_lengths,
        )
        self.assertIs(
            uniform_grid_domain_3d.cell_centers,
            uniform_grid_domain_3d.cell_centers,
        )


class TestEnsureHelpers(unittest.TestCase):

    def test_ensure_3d_uniform_grid_domain_accepts(
        self,
    ):
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            resolution=(4, 4, 4),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
        )
        domain_models.ensure_3d_uniform_grid_domain(uniform_grid_domain_3d=uniform_grid_domain_3d)

    def test_ensure_3d_uniform_grid_domain_rejects_wrong_type(
        self,
    ):
        with self.assertRaises(TypeError):
            domain_models.ensure_3d_uniform_grid_domain(
                uniform_grid_domain_3d=None,  # pyright: ignore[reportArgumentType]
            )

    def test_ensure_3d_periodic_uniform_grid_domain_accepts_fully_periodic(
        self,
    ):
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            resolution=(4, 4, 4),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
        )
        domain_models.ensure_3d_periodic_uniform_grid_domain(uniform_grid_domain_3d=uniform_grid_domain_3d)

    def test_ensure_3d_periodic_uniform_grid_domain_rejects_not_fully_periodic(
        self,
    ):
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=(True, False, True),
            resolution=(4, 4, 4),
            domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
        )
        with self.assertRaises(ValueError):
            domain_models.ensure_3d_periodic_uniform_grid_domain(
                uniform_grid_domain_3d=uniform_grid_domain_3d,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
