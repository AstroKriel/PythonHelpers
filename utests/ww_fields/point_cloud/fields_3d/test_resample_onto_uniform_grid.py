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
from jormi.ww_fields.point_cloud.fields_3d import domain_models as point_cloud_domain_models
from jormi.ww_fields.point_cloud.fields_3d import field_models as point_cloud_field_models
from jormi.ww_fields.point_cloud.fields_3d import resample_onto_uniform_grid
from jormi.ww_fields.uniform_grid.fields_3d import domain_models as uniform_grid_domain_models
from jormi.ww_fields.uniform_grid.fields_3d import field_models as uniform_grid_field_models

##
## === HELPERS
##

_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
_HALF_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.5,
    upper=1.0,
)
_WIDE_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.5,
)


def _make_uniform_grid_domain(
    *,
    x0_bounds: bounds_types.StrictlyIncreasingBounds,
    x0_is_periodic: bool,
) -> uniform_grid_domain_models.UniformGridDomain_3D:
    return uniform_grid_domain_models.UniformGridDomain_3D(
        periodicity=(x0_is_periodic, False, False),
        resolution=(4, 5, 6),
        domain_bounds=(x0_bounds, _UNIT_BOUNDS, _UNIT_BOUNDS),
    )


def _make_sfield_at_grid_centers(
    *,
    x0_is_periodic: bool,
) -> point_cloud_field_models.ScalarField_PointCloud:
    """A cloud with one cell at each cell centre of a unit grid, holding 0, 1, 2, ... in grid order."""
    uniform_grid_domain_3d = _make_uniform_grid_domain(
        x0_bounds=_UNIT_BOUNDS,
        x0_is_periodic=x0_is_periodic,
    )
    grid_positions = numpy.meshgrid(
        *uniform_grid_domain_3d.cell_centers,
        indexing="ij",
    )
    point_cloud_domain = point_cloud_domain_models.PointCloudDomain_3D(
        periodicity=uniform_grid_domain_3d.periodicity,
        domain_bounds=uniform_grid_domain_3d.domain_bounds,
        positions=numpy.stack([_axis_positions.ravel() for _axis_positions in grid_positions]),
    )
    return point_cloud_field_models.ScalarField_PointCloud.from_pointcloud_sarray(
        sarray_pointcloud=numpy.arange(uniform_grid_domain_3d.num_cells, dtype=float),
        point_cloud_domain=point_cloud_domain,
        field_name="density",
        latex_label=r"\rho",
        sim_time=1.5,
    )


##
## === TEST SUITES
##


class TestResampleSfield_NearestCell(unittest.TestCase):

    def test_cloud_on_the_grid_centres_is_recovered_exactly(
        self,
    ):
        uniform_grid_domain_3d = _make_uniform_grid_domain(
            x0_bounds=_UNIT_BOUNDS,
            x0_is_periodic=True,
        )
        sfield_3d = resample_onto_uniform_grid.resample_sfield_by_nearest_cell(
            _make_sfield_at_grid_centers(x0_is_periodic=True),
            uniform_grid_domain_3d=uniform_grid_domain_3d,
        )
        numpy.testing.assert_array_equal(
            uniform_grid_field_models.extract_3d_sarray(sfield_3d),
            numpy.arange(120.0).reshape(4, 5, 6),
        )
        self.assertIs(sfield_3d.domain, uniform_grid_domain_3d)

    def test_result_keeps_the_name_label_and_time(
        self,
    ):
        sfield_3d = resample_onto_uniform_grid.resample_sfield_by_nearest_cell(
            _make_sfield_at_grid_centers(x0_is_periodic=False),
            uniform_grid_domain_3d=_make_uniform_grid_domain(
                x0_bounds=_UNIT_BOUNDS,
                x0_is_periodic=False,
            ),
        )
        self.assertEqual(sfield_3d.field_name, "density")
        self.assertEqual(sfield_3d.latex_label, r"\rho")
        self.assertEqual(sfield_3d.sim_time, 1.5)

    def test_grid_may_cover_part_of_a_periodic_domain(
        self,
    ):
        sfield_3d = resample_onto_uniform_grid.resample_sfield_by_nearest_cell(
            _make_sfield_at_grid_centers(x0_is_periodic=True),
            uniform_grid_domain_3d=_make_uniform_grid_domain(
                x0_bounds=_HALF_BOUNDS,
                x0_is_periodic=False,
            ),
        )
        ## the four planes over [0.5, 1] read the last two planes of the cloud, twice each
        numpy.testing.assert_array_equal(
            uniform_grid_field_models.extract_3d_sarray(sfield_3d),
            numpy.arange(120.0).reshape(4, 5, 6)[[2, 2, 3, 3]],
        )


class TestResampleSfield_Validation(unittest.TestCase):

    def test_rejects_a_grid_that_does_not_fit_the_domain(
        self,
    ):
        rejected_cases = [
            ("sticks out", True, _WIDE_BOUNDS, False),
            ("periodic over part of a periodic axis", True, _HALF_BOUNDS, True),
            ("periodic over an open axis", False, _UNIT_BOUNDS, True),
        ]
        for case_name, cloud_is_periodic, x0_bounds, grid_is_periodic in rejected_cases:
            with self.subTest(case_name=case_name):
                sfield_pointcloud = _make_sfield_at_grid_centers(x0_is_periodic=cloud_is_periodic)
                uniform_grid_domain_3d = _make_uniform_grid_domain(
                    x0_bounds=x0_bounds,
                    x0_is_periodic=grid_is_periodic,
                )
                with self.assertRaises(ValueError):
                    resample_onto_uniform_grid.resample_sfield_by_nearest_cell(
                        sfield_pointcloud,
                        uniform_grid_domain_3d=uniform_grid_domain_3d,
                    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
