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
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models

##
## === HELPER FUNCTIONS
##


def create_full_domain() -> domain_models.UniformGridDomain_3D:
    return domain_models.UniformGridDomain_3D(
        periodicity=(True, True, False),
        resolution=(10, 6, 4),
        domain_bounds=(
            bounds_types.StrictlyIncreasingBounds(
                lower=-0.5,
                upper=0.5,
            ),
            bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=0.3,
            ),
            bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=2.0,
            ),
        ),
    )


def create_subdomain(
    *cell_range: slice,
) -> domain_models.Subdomain_3D:
    return domain_models.Subdomain_3D(
        full_domain=create_full_domain(),
        cell_range=cell_range,  # pyright: ignore[reportArgumentType]
    )


##
## === TEST SUITE
##


class TestSubdomain_3D_Geometry(unittest.TestCase):

    def test_resolution_and_periodicity_describe_the_cut_out(
        self,
    ):
        subdomain_3d = create_subdomain(slice(2, 5), slice(0, 6), slice(0, 4))
        self.assertEqual(subdomain_3d.resolution, (3, 6, 4))
        self.assertEqual(subdomain_3d.num_cells, 72)
        self.assertEqual(subdomain_3d.periodicity, (False, True, False))

    def test_cells_sit_where_they_do_in_the_full_domain(
        self,
    ):
        full_domain = create_full_domain()
        cell_range = (slice(7, 10), slice(1, 4), slice(2, 3))
        subdomain_3d = create_subdomain(*cell_range)
        self.assertEqual(subdomain_3d.cell_widths, full_domain.cell_widths)
        for axis_range, cell_centers, full_cell_centers in zip(
                cell_range,
                subdomain_3d.cell_centers,
                full_domain.cell_centers,
                strict=True,
        ):
            numpy.testing.assert_allclose(
                cell_centers,
                full_cell_centers[axis_range],
                rtol=1e-14,
                atol=1e-15,
            )

    def test_whole_range_has_the_bounds_of_the_full_domain(
        self,
    ):
        full_domain = create_full_domain()
        subdomain_3d = create_subdomain(slice(0, 10), slice(0, 6), slice(0, 4))
        self.assertEqual(subdomain_3d.domain_bounds, full_domain.domain_bounds)
        self.assertEqual(subdomain_3d.periodicity, full_domain.periodicity)


class TestSubdomain_3D_Identity(unittest.TestCase):

    def test_equal_and_hashable(
        self,
    ):
        subdomain_3d = create_subdomain(slice(2, 5), slice(0, 6), slice(0, 4))
        same_subdomain_3d = create_subdomain(slice(2, 5), slice(0, 6), slice(0, 4))
        other_subdomain_3d = create_subdomain(slice(3, 6), slice(0, 6), slice(0, 4))
        self.assertEqual(subdomain_3d, same_subdomain_3d)
        self.assertEqual(hash(subdomain_3d), hash(same_subdomain_3d))
        self.assertNotEqual(subdomain_3d, other_subdomain_3d)


class TestSubdomain_3D_Fields(unittest.TestCase):

    def test_field_holds_part_of_an_array_without_a_copy(
        self,
    ):
        sarray_3d = numpy.arange(240, dtype=numpy.float32).reshape((10, 6, 4))
        subdomain_3d = create_subdomain(slice(2, 5), slice(0, 6), slice(1, 4))
        sfield_3d = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=sarray_3d[subdomain_3d.cell_range],
            uniform_grid_domain_3d=subdomain_3d,
            field_name="density",
            latex_label=r"\rho",
        )
        subdomain_sarray_3d = field_models.extract_3d_sarray(sfield_3d)
        self.assertTrue(
            numpy.shares_memory(
                subdomain_sarray_3d,
                sarray_3d,
            ),
        )
        self.assertEqual(subdomain_sarray_3d.dtype, numpy.float32)

    def test_rejects_an_array_of_the_full_domain(
        self,
    ):
        with self.assertRaises(ValueError):
            field_models.ScalarField_3D.from_3d_sarray(
                sarray_3d=numpy.zeros((10, 6, 4)),
                uniform_grid_domain_3d=create_subdomain(slice(2, 5), slice(0, 6), slice(0, 4)),
                field_name="density",
                latex_label=r"\rho",
            )


class TestSubdomain_3D_Validation(unittest.TestCase):

    def test_rejects_bad_cell_ranges(
        self,
    ):
        for axis_range in (slice(0, 11), slice(-1, 4), slice(4, 4), slice(None, 4), slice(0, 4, 2)):
            with self.subTest(axis_range=axis_range), self.assertRaisesRegex(ValueError, "cell_range"):
                create_subdomain(axis_range, slice(0, 6), slice(0, 4))

    def test_rejects_a_range_for_too_few_axes(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            create_subdomain(slice(0, 10), slice(0, 6))

    def test_rejects_a_subdomain_as_the_full_domain(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "whole domain"):
            domain_models.Subdomain_3D(
                full_domain=create_subdomain(slice(2, 5), slice(0, 6), slice(0, 4)),
                cell_range=(slice(0, 1), slice(0, 1), slice(0, 1)),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
