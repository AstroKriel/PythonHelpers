## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## third-party
import numpy

## personal
from heimdall import bounds_types

## local
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_2d import domain_models, field_models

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


def _make_2d_uniform_grid_domain(
    resolution: tuple[int, int] = (4, 4),
) -> domain_models.UniformGridDomain_2D:
    return domain_models.UniformGridDomain_2D(
        periodicity=(True, True),
        resolution=resolution,
        domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
    )


def _make_sliced_domain_2d(
    *,
    resolution: tuple[int, int] = (4, 4),
    out_of_plane_axis: int = 2,
    slice_index: int = 0,
    slice_position: float = 0.125,
) -> domain_models.UniformGridDomain_2D_Sliced3D:
    return domain_models.UniformGridDomain_2D_Sliced3D.from_slice(
        periodicity=(True, True),
        resolution=resolution,
        domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
        out_of_plane_axis=out_of_plane_axis,
        slice_index=slice_index,
        slice_position=slice_position,
    )


def _make_sfield_2d(
    *,
    resolution: tuple[int, int] = (4, 4),
    label: str = "test_scalar_2d",
    sim_time: float | None = None,
    use_sliced_domain: bool = False,
) -> field_models.ScalarField_2D:
    if use_sliced_domain:
        uniform_grid_domain_2d = _make_sliced_domain_2d(resolution=resolution)
    else:
        uniform_grid_domain_2d = _make_2d_uniform_grid_domain(resolution)
    return field_models.ScalarField_2D.from_2d_sarray(
        sarray_2d=numpy.ones(resolution),
        uniform_grid_domain_2d=uniform_grid_domain_2d,
        field_name=label,
        latex_label=label,
        sim_time=sim_time,
    )


def _make_vfield_2d(
    *,
    resolution: tuple[int, int] = (4, 4),
    label: str = "test_vector_2d",
    sim_time: float | None = None,
    use_sliced_domain: bool = False,
) -> field_models.VectorField_2D:
    if use_sliced_domain:
        uniform_grid_domain_2d = _make_sliced_domain_2d(resolution=resolution)
    else:
        uniform_grid_domain_2d = _make_2d_uniform_grid_domain(resolution)
    return field_models.VectorField_2D.from_2d_varray(
        varray_2d=numpy.ones((2, ) + resolution),
        uniform_grid_domain_2d=uniform_grid_domain_2d,
        field_name=label,
        latex_label=label,
        sim_time=sim_time,
    )


##
## === TEST SUITES
##


class TestScalarField2D_Construction(unittest.TestCase):

    def test_valid_construction_via_from_2d_sarray(
        self,
    ):
        sfield = _make_sfield_2d()
        self.assertIsInstance(
            sfield,
            field_models.ScalarField_2D,
        )

    def test_label_is_stored(
        self,
    ):
        sfield = _make_sfield_2d(label="temperature")
        self.assertEqual(
            sfield.latex_label,
            "temperature",
        )

    def test_sim_time_is_stored(
        self,
    ):
        sfield = _make_sfield_2d(sim_time=1.5)
        assert sfield.sim_time is not None
        self.assertAlmostEqual(
            sfield.sim_time,
            1.5,
        )

    def test_sim_time_none_allowed(
        self,
    ):
        sfield = _make_sfield_2d(sim_time=None)
        self.assertIsNone(
            sfield.sim_time,
        )

    def test_domain_is_stored(
        self,
    ):
        domain = _make_2d_uniform_grid_domain()
        sfield = field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=numpy.ones((4, 4)),
            uniform_grid_domain_2d=domain,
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
            field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=numpy.ones((4, 4)),
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
                field_name="",
                latex_label="q",
            )

    def test_wrong_array_rank_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=numpy.ones((4,)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_3d_array_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=numpy.ones((4, 4, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_resolution_mismatch_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=numpy.ones((4, 4)),
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(resolution=(8, 8)),
                field_name="bad",
                latex_label="bad",
            )

    def test_frozen_immutability(
        self,
    ):
        sfield = _make_sfield_2d()
        with self.assertRaises((
                dataclasses.FrozenInstanceError,
                AttributeError,
                TypeError,
        )):
            sfield.field_name = "modified"  # pyright: ignore[reportAttributeAccessIssue]


class TestScalarField2D_Properties(unittest.TestCase):

    def test_fdata_is_scalar(
        self,
    ):
        sfield = _make_sfield_2d()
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
        sfield = _make_sfield_2d()
        self.assertEqual(
            sfield.fdata.num_ranks,
            0,
        )

    def test_fdata_num_comps(
        self,
    ):
        sfield = _make_sfield_2d()
        self.assertEqual(
            sfield.fdata.num_comps,
            1,
        )

    def test_fdata_num_sdims(
        self,
    ):
        sfield = _make_sfield_2d()
        self.assertEqual(
            sfield.fdata.num_sdims,
            2,
        )

    def test_fdata_sdims_shape(
        self,
    ):
        sfield = _make_sfield_2d(resolution=(3, 7))
        self.assertEqual(
            sfield.fdata.sdims_shape,
            (3, 7),
        )

    def test_fdata_comps_shape_is_empty_for_scalar(
        self,
    ):
        sfield = _make_sfield_2d()
        self.assertEqual(
            sfield.fdata.comps_shape,
            (),
        )

    def test_fdata_shape_equals_resolution_for_scalar(
        self,
    ):
        sfield = _make_sfield_2d(resolution=(3, 7))
        self.assertEqual(
            sfield.fdata.shape,
            (3, 7),
        )

    def test_fdata_array_values_preserved(
        self,
    ):
        sarray = numpy.arange(12, dtype=float).reshape((3, 4))
        domain = _make_2d_uniform_grid_domain(resolution=(3, 4))
        sfield = field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=sarray,
            uniform_grid_domain_2d=domain,
            field_name="q",
            latex_label="q",
        )
        self.assertTrue(
            numpy.array_equal(
                sfield.fdata.farray,
                sarray,
            ),
        )


class TestScalarField2D_IsSlicedFrom3D(unittest.TestCase):

    def test_plain_2d_domain_not_sliced(
        self,
    ):
        sfield = _make_sfield_2d(use_sliced_domain=False)
        self.assertFalse(
            sfield.is_sliced_from_3d,
        )

    def test_sliced_3d_domain_is_detected(
        self,
    ):
        sfield = _make_sfield_2d(use_sliced_domain=True)
        self.assertTrue(
            sfield.is_sliced_from_3d,
        )

    def test_sliced_domain_metadata_accessible(
        self,
    ):
        sliced_domain = _make_sliced_domain_2d(
            out_of_plane_axis=1,
            slice_index=2,
            slice_position=0.25,
        )
        sfield = field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=numpy.ones((4, 4)),
            uniform_grid_domain_2d=sliced_domain,
            field_name="q",
            latex_label="q",
        )
        self.assertTrue(
            sfield.is_sliced_from_3d,
        )
        self.assertIsInstance(
            sfield.domain,
            domain_models.UniformGridDomain_2D_Sliced3D,
        )
        sliced_3d_domain = sfield.domain
        assert isinstance(
            sliced_3d_domain,
            domain_models.UniformGridDomain_2D_Sliced3D,
        )
        self.assertIs(
            sliced_3d_domain.out_of_plane_axis,
            cartesian_axes.CartesianAxis_3D.X1,
        )
        self.assertEqual(
            sliced_3d_domain.slice_index,
            2,
        )
        self.assertAlmostEqual(
            sliced_3d_domain.slice_position,
            0.25,
        )


class TestVectorField2D_Construction(unittest.TestCase):

    def test_valid_construction_via_from_2d_varray(
        self,
    ):
        vfield = _make_vfield_2d()
        self.assertIsInstance(
            vfield,
            field_models.VectorField_2D,
        )

    def test_label_is_stored(
        self,
    ):
        vfield = _make_vfield_2d(label="velocity_2d")
        self.assertEqual(
            vfield.latex_label,
            "velocity_2d",
        )

    def test_sim_time_is_stored(
        self,
    ):
        vfield = _make_vfield_2d(sim_time=0.5)
        assert vfield.sim_time is not None
        self.assertAlmostEqual(
            vfield.sim_time,
            0.5,
        )

    def test_wrong_leading_dim_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_2D.from_2d_varray(
                varray_2d=numpy.ones((3, 4, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_wrong_array_rank_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_2D.from_2d_varray(
                varray_2d=numpy.ones((2, 4)),  # pyright: ignore[reportArgumentType]
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
                field_name="bad",
                latex_label="bad",
            )

    def test_resolution_mismatch_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_2D.from_2d_varray(
                varray_2d=numpy.ones((2, 4, 4)),
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(resolution=(8, 8)),
                field_name="bad",
                latex_label="bad",
            )

    def test_empty_label_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.VectorField_2D.from_2d_varray(
                varray_2d=numpy.ones((2, 4, 4)),
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
                field_name="",
                latex_label=r"\vec{q}",
            )

    def test_frozen_immutability(
        self,
    ):
        vfield = _make_vfield_2d()
        with self.assertRaises((dataclasses.FrozenInstanceError, AttributeError, TypeError)):
            vfield.field_name = "modified"  # pyright: ignore[reportAttributeAccessIssue]


class TestVectorField2D_Properties(unittest.TestCase):

    def test_fdata_is_vector(
        self,
    ):
        vfield = _make_vfield_2d()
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
        vfield = _make_vfield_2d()
        self.assertEqual(
            vfield.fdata.num_ranks,
            1,
        )

    def test_fdata_num_comps(
        self,
    ):
        vfield = _make_vfield_2d()
        self.assertEqual(
            vfield.fdata.num_comps,
            2,
        )

    def test_fdata_num_sdims(
        self,
    ):
        vfield = _make_vfield_2d()
        self.assertEqual(
            vfield.fdata.num_sdims,
            2,
        )

    def test_fdata_sdims_shape(
        self,
    ):
        vfield = _make_vfield_2d(resolution=(3, 7))
        self.assertEqual(
            vfield.fdata.sdims_shape,
            (3, 7),
        )

    def test_fdata_comps_shape(
        self,
    ):
        vfield = _make_vfield_2d()
        self.assertEqual(
            vfield.fdata.comps_shape,
            (2, ),
        )

    def test_fdata_shape_includes_component_axis(
        self,
    ):
        vfield = _make_vfield_2d(resolution=(3, 7))
        self.assertEqual(
            vfield.fdata.shape,
            (2, 3, 7),
        )

    def test_fdata_array_values_preserved(
        self,
    ):
        varray = numpy.arange(24, dtype=float).reshape((2, 3, 4))
        domain = _make_2d_uniform_grid_domain(resolution=(3, 4))
        vfield = field_models.VectorField_2D.from_2d_varray(
            varray_2d=varray,
            uniform_grid_domain_2d=domain,
            field_name="q",
            latex_label=r"\vec{q}",
        )
        self.assertTrue(
            numpy.array_equal(
                vfield.fdata.farray,
                varray,
            ),
        )


class TestVectorField2D_IsSlicedFrom3D(unittest.TestCase):

    def test_plain_2d_domain_not_sliced(
        self,
    ):
        vfield = _make_vfield_2d(use_sliced_domain=False)
        self.assertFalse(
            vfield.is_sliced_from_3d,
        )

    def test_sliced_3d_domain_is_detected(
        self,
    ):
        vfield = _make_vfield_2d(use_sliced_domain=True)
        self.assertTrue(
            vfield.is_sliced_from_3d,
        )

    def test_sliced_domain_metadata_accessible(
        self,
    ):
        sliced_domain = _make_sliced_domain_2d(
            out_of_plane_axis=0,
            slice_index=3,
            slice_position=0.75,
        )
        vfield = field_models.VectorField_2D.from_2d_varray(
            varray_2d=numpy.ones((2, 4, 4)),
            uniform_grid_domain_2d=sliced_domain,
            field_name="q",
            latex_label=r"\vec{q}",
        )
        self.assertTrue(
            vfield.is_sliced_from_3d,
        )
        self.assertIsInstance(
            vfield.domain,
            domain_models.UniformGridDomain_2D_Sliced3D,
        )
        sliced_3d_domain = vfield.domain
        assert isinstance(
            sliced_3d_domain,
            domain_models.UniformGridDomain_2D_Sliced3D,
        )
        self.assertIs(
            sliced_3d_domain.out_of_plane_axis,
            cartesian_axes.CartesianAxis_3D.X0,
        )
        self.assertEqual(
            sliced_3d_domain.slice_index,
            3,
        )
        self.assertAlmostEqual(
            sliced_3d_domain.slice_position,
            0.75,
        )


class TestExtract2dSarray(unittest.TestCase):

    def test_returns_ndarray(
        self,
    ):
        sfield = _make_sfield_2d()
        result = field_models.extract_2d_sarray(sfield_2d=sfield)
        self.assertIsInstance(
            result,
            numpy.ndarray,
        )

    def test_shape_matches_resolution(
        self,
    ):
        sfield = _make_sfield_2d(resolution=(3, 7))
        result = field_models.extract_2d_sarray(sfield_2d=sfield)
        self.assertEqual(
            result.shape,
            (3, 7),
        )

    def test_values_preserved(
        self,
    ):
        sarray = numpy.arange(12, dtype=float).reshape((3, 4))
        sfield = field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=sarray,
            uniform_grid_domain_2d=_make_2d_uniform_grid_domain(resolution=(3, 4)),
            field_name="q",
            latex_label="q",
        )
        result = field_models.extract_2d_sarray(sfield_2d=sfield)
        self.assertTrue(
            numpy.array_equal(
                result,
                sarray,
            ),
        )

    def test_wrong_type_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.extract_2d_sarray(sfield_2d="not_a_field")  # pyright: ignore[reportArgumentType]


class TestExtract2dVarray(unittest.TestCase):

    def test_returns_ndarray(
        self,
    ):
        vfield = _make_vfield_2d()
        result = field_models.extract_2d_varray(vfield_2d=vfield)
        self.assertIsInstance(
            result,
            numpy.ndarray,
        )

    def test_shape_matches_resolution(
        self,
    ):
        vfield = _make_vfield_2d(resolution=(3, 7))
        result = field_models.extract_2d_varray(vfield_2d=vfield)
        self.assertEqual(
            result.shape,
            (2, 3, 7),
        )

    def test_values_preserved(
        self,
    ):
        varray = numpy.arange(24, dtype=float).reshape((2, 3, 4))
        vfield = field_models.VectorField_2D.from_2d_varray(
            varray_2d=varray,
            uniform_grid_domain_2d=_make_2d_uniform_grid_domain(resolution=(3, 4)),
            field_name="q",
            latex_label=r"\vec{q}",
        )
        result = field_models.extract_2d_varray(vfield_2d=vfield)
        self.assertTrue(
            numpy.array_equal(
                result,
                varray,
            ),
        )

    def test_wrong_type_raises(
        self,
    ):
        with self.assertRaises((TypeError, ValueError)):
            field_models.extract_2d_varray(vfield_2d="not_a_field")  # pyright: ignore[reportArgumentType]


class TestSlicedVectorFields2D_Construction(unittest.TestCase):

    def test_valid_construction_via_from_2d_varray(
        self,
    ):
        sliced_vfields = field_models.SlicedVectorFields_2D.from_2d_varray(
            varray_2d=numpy.ones((3, 4, 4)),
            uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
            field_name="b",
            latex_label=r"\vec{b}",
        )
        self.assertEqual(sliced_vfields.outofplane_sfield_2d.fdata.farray.shape, (4, 4))

    def test_two_component_varray_raises(
        self,
    ):
        with self.assertRaises(ValueError):
            field_models.SlicedVectorFields_2D.from_2d_varray(
                varray_2d=numpy.ones((2, 4, 4)),
                uniform_grid_domain_2d=_make_2d_uniform_grid_domain(),
                field_name="b",
                latex_label=r"\vec{b}",
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
