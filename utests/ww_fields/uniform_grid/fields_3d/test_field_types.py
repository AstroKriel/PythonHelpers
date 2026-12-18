## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest
from typing import Any

## third-party
import numpy

## local
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_tolerances

##
## === CONSTANTS
##

_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)

##
## === HELPERS
##


def _make_3d_uniform_grid_domain(
    resolution: tuple[int, int, int] = (4, 4, 4),
) -> domain_models.UniformGridDomain_3D:
    return domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=resolution,
        domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
    )


def _make_sfield_3d(
    *,
    resolution: tuple[int, int, int] = (4, 4, 4),
    label: str = "test_scalar",
    sim_time: float | None = None,
) -> field_models.ScalarField_3D:
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=numpy.ones(resolution),
        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution),
        field_name=label,
        latex_label=label,
        sim_time=sim_time,
    )


def _make_vfield_3d(
    *,
    resolution: tuple[int, int, int] = (4, 4, 4),
    label: str = "test_vector",
    sim_time: float | None = None,
) -> field_models.VectorField_3D:
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=numpy.ones((3, ) + resolution),
        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution),
        field_name=label,
        latex_label=label,
        sim_time=sim_time,
    )


def _make_r2tfield_3d(
    *,
    resolution: tuple[int, int, int] = (4, 4, 4),
    label: str = "test_tensor",
    sim_time: float | None = None,
) -> field_models.RankTwoTensorField_3D:
    return field_models.RankTwoTensorField_3D.from_3d_r2tarray(
        r2tarray_3d=numpy.ones((3, 3) + resolution),
        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution),
        field_name=label,
        latex_label=label,
        sim_time=sim_time,
    )


def _make_unit_varray_3d(
    resolution: tuple[int, int, int],
) -> numpy.ndarray[Any, numpy.dtype[numpy.float64]]:
    """Return a (3, Nx, Ny, Nz) array with unit vectors pointing in the x0 direction."""
    varray = numpy.zeros((3, ) + resolution)
    varray[0] = 1.0
    return varray


##
## === TEST SUITES
##


class TestScalarField3D_Construction(unittest.TestCase):

    def test_valid_construction_via_from_3d_sarray(
        self,
    ):
        sfield = _make_sfield_3d()
        self.assertIsInstance(
            sfield,
            field_models.ScalarField_3D,
        )

    def test_label_is_stored(
        self,
    ):
        sfield = _make_sfield_3d(label="pressure")
        self.assertEqual(
            sfield.latex_label,
            "pressure",
        )

    def test_sim_time_is_stored(
        self,
    ):
        sfield = _make_sfield_3d(sim_time=1.5)
        assert sfield.sim_time is not None
        self.assertAlmostEqual(
            sfield.sim_time,
            1.5,
        )

    def test_sim_time_none_allowed(
        self,
    ):
        sfield = _make_sfield_3d(sim_time=None)
        self.assertIsNone(
            sfield.sim_time,
        )

    def test_domain_is_stored(
        self,
    ):
        domain = _make_3d_uniform_grid_domain()
        sfield = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=numpy.ones((4, 4, 4)),
            uniform_grid_domain_3d=domain,
            field_name="q",
            latex_label="q",
        )
        self.assertEqual(
            sfield.domain,
            domain,
        )

    def test_empty_label_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.ScalarField_3D.from_3d_sarray(
                sarray_3d=numpy.ones((4, 4, 4)),
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                field_name="",
                latex_label="q",
            )

    def test_invalid_field_name_raises(
        self,
    ):
        for bad_name in ("Velocity", r"\vec{v}", "my field", "_private", "2fast"):
            with self.subTest(field_name=bad_name):
                with self.assertRaises((TypeError, ValueError)):
                    field_models.ScalarField_3D.from_3d_sarray(
                        sarray_3d=numpy.ones((4, 4, 4)),
                        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                        field_name=bad_name,
                        latex_label="q",
                    )

    def test_wrong_array_rank_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.ScalarField_3D.from_3d_sarray(
                sarray_3d=numpy.ones((4, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_resolution_mismatch_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.ScalarField_3D.from_3d_sarray(
                sarray_3d=numpy.ones((4, 4, 4)),
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution=(8, 8, 8)),
                field_name="bad",
                latex_label="bad",
            )

    def test_frozen_immutability(
        self,
    ):
        sfield = _make_sfield_3d()
        with self.assertRaises((dataclasses.FrozenInstanceError, AttributeError, TypeError)):
            sfield.field_name = "modified"  # pyright: ignore[reportAttributeAccessIssue]


class TestScalarField3D_Properties(unittest.TestCase):

    def test_fdata_is_scalar(
        self,
    ):
        sfield = _make_sfield_3d()
        self.assertTrue(
            sfield.fdata.is_scalar,
        )
        self.assertFalse(
            sfield.fdata.is_vector,
        )
        self.assertFalse(
            sfield.fdata.is_tensor,
        )

    def test_fdata_num_ranks(
        self,
    ):
        sfield = _make_sfield_3d()
        self.assertEqual(
            sfield.fdata.num_ranks,
            0,
        )

    def test_fdata_num_comps(
        self,
    ):
        sfield = _make_sfield_3d()
        self.assertEqual(
            sfield.fdata.num_comps,
            1,
        )

    def test_fdata_num_sdims(
        self,
    ):
        sfield = _make_sfield_3d()
        self.assertEqual(
            sfield.fdata.num_sdims,
            3,
        )

    def test_fdata_sdims_shape(
        self,
    ):
        sfield = _make_sfield_3d(resolution=(3, 5, 7))
        self.assertEqual(
            sfield.fdata.sdims_shape,
            (3, 5, 7),
        )

    def test_fdata_comps_shape_is_empty_for_scalar(
        self,
    ):
        sfield = _make_sfield_3d()
        self.assertEqual(
            sfield.fdata.comps_shape,
            (),
        )

    def test_fdata_shape_equals_resolution_for_scalar(
        self,
    ):
        sfield = _make_sfield_3d(resolution=(3, 5, 7))
        self.assertEqual(
            sfield.fdata.shape,
            (3, 5, 7),
        )

    def test_fdata_array_values_preserved(
        self,
    ):
        sarray = numpy.arange(24, dtype=float).reshape((2, 3, 4))
        domain = _make_3d_uniform_grid_domain(resolution=(2, 3, 4))
        sfield = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=sarray,
            uniform_grid_domain_3d=domain,
            field_name="q",
            latex_label="q",
        )
        self.assertTrue(
            numpy.array_equal(
                sfield.fdata.farray,
                sarray,
            ),
        )


class TestVectorField3D_Construction(unittest.TestCase):

    def test_valid_construction_via_from_3d_varray(
        self,
    ):
        vfield = _make_vfield_3d()
        self.assertIsInstance(
            vfield,
            field_models.VectorField_3D,
        )

    def test_label_is_stored(
        self,
    ):
        vfield = _make_vfield_3d(label="velocity")
        self.assertEqual(
            vfield.latex_label,
            "velocity",
        )

    def test_sim_time_is_stored(
        self,
    ):
        vfield = _make_vfield_3d(sim_time=3.0)
        assert vfield.sim_time is not None
        self.assertAlmostEqual(
            vfield.sim_time,
            3.0,
        )

    def test_wrong_leading_dim_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_3D.from_3d_varray(
                varray_3d=numpy.ones((2, 4, 4, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_wrong_array_rank_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_3D.from_3d_varray(
                varray_3d=numpy.ones((3, 4, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_resolution_mismatch_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_3D.from_3d_varray(
                varray_3d=numpy.ones((3, 4, 4, 4)),
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution=(8, 8, 8)),
                field_name="bad",
                latex_label="bad",
            )

    def test_empty_label_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_3D.from_3d_varray(
                varray_3d=numpy.ones((3, 4, 4, 4)),
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                field_name="",
                latex_label=r"\vec{q}",
            )

    def test_frozen_immutability(
        self,
    ):
        vfield = _make_vfield_3d()
        with self.assertRaises((dataclasses.FrozenInstanceError, AttributeError, TypeError)):
            vfield.field_name = "modified"  # pyright: ignore[reportAttributeAccessIssue]


class TestVectorField3D_Properties(unittest.TestCase):

    def test_fdata_is_vector(
        self,
    ):
        vfield = _make_vfield_3d()
        self.assertTrue(
            vfield.fdata.is_vector,
        )
        self.assertFalse(
            vfield.fdata.is_scalar,
        )
        self.assertFalse(
            vfield.fdata.is_tensor,
        )

    def test_fdata_num_ranks(
        self,
    ):
        vfield = _make_vfield_3d()
        self.assertEqual(
            vfield.fdata.num_ranks,
            1,
        )

    def test_fdata_num_comps(
        self,
    ):
        vfield = _make_vfield_3d()
        self.assertEqual(
            vfield.fdata.num_comps,
            3,
        )

    def test_fdata_num_sdims(
        self,
    ):
        vfield = _make_vfield_3d()
        self.assertEqual(
            vfield.fdata.num_sdims,
            3,
        )

    def test_fdata_sdims_shape(
        self,
    ):
        vfield = _make_vfield_3d(resolution=(3, 5, 7))
        self.assertEqual(
            vfield.fdata.sdims_shape,
            (3, 5, 7),
        )

    def test_fdata_comps_shape(
        self,
    ):
        vfield = _make_vfield_3d()
        self.assertEqual(
            vfield.fdata.comps_shape,
            (3, ),
        )

    def test_fdata_shape_includes_component_axis(
        self,
    ):
        vfield = _make_vfield_3d(resolution=(3, 5, 7))
        self.assertEqual(
            vfield.fdata.shape,
            (3, 3, 5, 7),
        )

    def test_default_comp_axes(
        self,
    ):
        vfield = _make_vfield_3d()
        self.assertEqual(
            vfield.comp_axes,
            cartesian_axes.DEFAULT_3D_AXES_ORDER,
        )


class TestRankTwoTensorField3D_Construction(unittest.TestCase):

    def test_valid_construction_via_from_3d_r2tarray(
        self,
    ):
        r2tfield = _make_r2tfield_3d()
        self.assertIsInstance(
            r2tfield,
            field_models.RankTwoTensorField_3D,
        )

    def test_label_is_stored(
        self,
    ):
        r2tfield = _make_r2tfield_3d(label="velocity_gradient")
        self.assertEqual(
            r2tfield.latex_label,
            "velocity_gradient",
        )

    def test_sim_time_is_stored(
        self,
    ):
        r2tfield = _make_r2tfield_3d(sim_time=2.5)
        assert r2tfield.sim_time is not None
        self.assertAlmostEqual(
            r2tfield.sim_time,
            2.5,
        )

    def test_wrong_leading_dims_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.RankTwoTensorField_3D.from_3d_r2tarray(
                r2tarray_3d=numpy.ones((3, 2, 4, 4, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_wrong_array_rank_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.RankTwoTensorField_3D.from_3d_r2tarray(
                r2tarray_3d=numpy.ones((3, 4, 4, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_resolution_mismatch_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.RankTwoTensorField_3D.from_3d_r2tarray(
                r2tarray_3d=numpy.ones((3, 3, 4, 4, 4)),
                uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution=(8, 8, 8)),
                field_name="bad",
                latex_label="bad",
            )


class TestRankTwoTensorField3D_Properties(unittest.TestCase):

    def test_fdata_is_tensor(
        self,
    ):
        r2tfield = _make_r2tfield_3d()
        self.assertTrue(
            r2tfield.fdata.is_tensor,
        )
        self.assertFalse(
            r2tfield.fdata.is_scalar,
        )
        self.assertFalse(
            r2tfield.fdata.is_vector,
        )

    def test_fdata_num_ranks(
        self,
    ):
        r2tfield = _make_r2tfield_3d()
        self.assertEqual(
            r2tfield.fdata.num_ranks,
            2,
        )

    def test_fdata_num_comps(
        self,
    ):
        r2tfield = _make_r2tfield_3d()
        self.assertEqual(
            r2tfield.fdata.num_comps,
            9,
        )

    def test_fdata_shape_includes_both_component_axes(
        self,
    ):
        r2tfield = _make_r2tfield_3d(resolution=(3, 5, 7))
        self.assertEqual(
            r2tfield.fdata.shape,
            (3, 3, 3, 5, 7),
        )


class TestVectorField3D_ExtractVcomp(unittest.TestCase):

    def setUp(
        self,
    ):
        self._resolution = (4, 5, 6)
        random_generator =numpy.random.default_rng(0)
        self._varray = random_generator.standard_normal((3, ) + self._resolution)
        self._vfield = field_models.VectorField_3D.from_3d_varray(
            varray_3d=self._varray,
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(self._resolution),
            field_name="q",
            latex_label=r"\vec{q}",
        )

    def test_extract_vcomp_x0_shape(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(
            comp_axis=cartesian_axes.CartesianAxis_3D.X0,
        )
        self.assertEqual(
            sarray.shape,
            self._resolution,
        )

    def test_extract_vcomp_x1_shape(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(
            comp_axis=cartesian_axes.CartesianAxis_3D.X1,
        )
        self.assertEqual(
            sarray.shape,
            self._resolution,
        )

    def test_extract_vcomp_x2_shape(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(
            comp_axis=cartesian_axes.CartesianAxis_3D.X2,
        )
        self.assertEqual(
            sarray.shape,
            self._resolution,
        )

    def test_extract_vcomp_x0_values(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(
            comp_axis=cartesian_axes.CartesianAxis_3D.X0,
        )
        self.assertTrue(
            numpy.array_equal(
                sarray,
                self._varray[0],
            ),
        )

    def test_extract_vcomp_x1_values(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(
            comp_axis=cartesian_axes.CartesianAxis_3D.X1,
        )
        self.assertTrue(
            numpy.array_equal(
                sarray,
                self._varray[1],
            ),
        )

    def test_extract_vcomp_x2_values(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(
            comp_axis=cartesian_axes.CartesianAxis_3D.X2,
        )
        self.assertTrue(
            numpy.array_equal(
                sarray,
                self._varray[2],
            ),
        )

    def test_extract_vcomp_by_integer_axis(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(comp_axis=0)
        self.assertTrue(
            numpy.array_equal(
                sarray,
                self._varray[0],
            ),
        )

    def test_extract_vcomp_by_string_axis(
        self,
    ):
        sarray = self._vfield.extract_vcomp_3d_sarray(comp_axis="x1")
        self.assertTrue(
            numpy.array_equal(
                sarray,
                self._varray[1],
            ),
        )


class TestUnitVectorField3D(unittest.TestCase):

    def _make_unit_vfield(
        self,
        *,
        resolution: tuple[int, int, int] = (4, 4, 4),
    ) -> field_models.VectorField_3D:
        return field_models.VectorField_3D.from_3d_varray(
            varray_3d=_make_unit_varray_3d(resolution),
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution),
            field_name="unit_v",
            latex_label="unit_v",
        )

    def test_valid_unit_vectors_accepted(
        self,
    ):
        vfield = self._make_unit_vfield()
        uvfield = field_models.UnitVectorField_3D.from_3d_vfield(vfield)
        self.assertIsInstance(
            uvfield,
            field_models.UnitVectorField_3D,
        )

    def test_non_unit_vectors_raise(
        self,
    ):
        vfield = _make_vfield_3d()  # magnitude = sqrt(3), not 1
        with self.assertRaises(ValueError):
            field_models.UnitVectorField_3D.from_3d_vfield(vfield)

    def test_as_3d_uvfield_function_accepts_unit_field(
        self,
    ):
        vfield = self._make_unit_vfield()
        uvfield = field_models.as_3d_uvfield(vfield_3d=vfield)
        self.assertIsInstance(
            uvfield,
            field_models.UnitVectorField_3D,
        )

    def test_uvfield_is_subtype_of_vfield(
        self,
    ):
        vfield = self._make_unit_vfield()
        uvfield = field_models.UnitVectorField_3D.from_3d_vfield(vfield)
        self.assertIsInstance(
            uvfield,
            field_models.VectorField_3D,
        )

    def test_from_3d_vfield_preserves_label_and_sim_time(
        self,
    ):
        vfield = field_models.VectorField_3D.from_3d_varray(
            varray_3d=_make_unit_varray_3d((4, 4, 4)),
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
            field_name="my_label",
            latex_label="my_label",
            sim_time=2.5,
        )
        uvfield = field_models.UnitVectorField_3D.from_3d_vfield(vfield)
        self.assertEqual(
            uvfield.latex_label,
            "my_label",
        )
        assert uvfield.sim_time is not None
        self.assertAlmostEqual(
            uvfield.sim_time,
            2.5,
        )
        self.assertEqual(
            uvfield.domain,
            vfield.domain,
        )

    def test_custom_tolerance_accepts_slightly_off_unit(
        self,
    ):
        varray = _make_unit_varray_3d((4, 4, 4))
        varray[0] *= 1.0001  # 0.01 percent deviation
        vfield = field_models.VectorField_3D.from_3d_varray(
            varray_3d=varray,
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
            field_name="approx_unit",
            latex_label="approx_unit",
        )
        uvfield = field_models.UnitVectorField_3D.from_3d_vfield(
            vfield,
            tolerance=validate_tolerances.Tolerance(absolute=1e-2),
        )
        self.assertIsInstance(
            uvfield,
            field_models.UnitVectorField_3D,
        )

    def test_tight_tolerance_rejects_slightly_off_unit(
        self,
    ):
        varray = _make_unit_varray_3d((4, 4, 4))
        varray[0] *= 1.01  # 1 percent deviation
        vfield = field_models.VectorField_3D.from_3d_varray(
            varray_3d=varray,
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
            field_name="approx_unit",
            latex_label="approx_unit",
        )
        with self.assertRaises(ValueError):
            field_models.UnitVectorField_3D.from_3d_vfield(
                vfield,
                tolerance=validate_tolerances.Tolerance(absolute=1e-6),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
