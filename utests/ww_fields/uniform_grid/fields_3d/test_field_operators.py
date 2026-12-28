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
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
    field_operators,
)

##
## === HELPERS
##

_RESOLUTION = (8, 8, 8)
_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
_DOUBLE_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=2.0,
)
_DOMAIN_BOUNDS = (_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS)


def _make_3d_uniform_grid_domain(
    *,
    resolution: tuple[int, int, int] = _RESOLUTION,
    domain_bounds: tuple[
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
    ] = _DOMAIN_BOUNDS,
) -> domain_models.UniformGridDomain_3D:
    return domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=resolution,
        domain_bounds=domain_bounds,
    )


def _make_constant_sfield(
    *,
    value: float,
    resolution: tuple[int, int, int] = _RESOLUTION,
    label: str = "q",
) -> field_models.ScalarField_3D:
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=numpy.full(resolution, value),
        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(resolution=resolution),
        field_name=label,
        latex_label=label,
    )


def _make_constant_vfield(
    *,
    value_in_x0: float,
    value_in_x1: float,
    value_in_x2: float,
    resolution: tuple[int, int, int] = _RESOLUTION,
    domain_bounds: tuple[
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
    ] = _DOMAIN_BOUNDS,
) -> field_models.VectorField_3D:
    varray = numpy.zeros((3, ) + resolution)
    varray[0] = value_in_x0
    varray[1] = value_in_x1
    varray[2] = value_in_x2
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=varray,
        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(
            resolution=resolution,
            domain_bounds=domain_bounds,
        ),
        field_name="q",
        latex_label=r"\vec{q}",
    )


##
## === TEST SUITES
##


class TestScalarFieldRms(unittest.TestCase):

    def test_rms_returns_float(
        self,
    ):
        self.assertIsInstance(
            field_operators.compute_sfield_rms(
                sfield_3d=_make_constant_sfield(
                    value=2.0,
                ),
            ),
            float,
        )


class TestScalarFieldVolumeIntegral(unittest.TestCase):

    def test_volume_integral_returns_float(
        self,
    ):
        self.assertIsInstance(
            field_operators.compute_sfield_volume_integral(
                sfield_3d=_make_constant_sfield(
                    value=1.0,
                ),
            ),
            float,
        )


class TestScalarFieldGradient(unittest.TestCase):

    def test_gradient_returns_vector_field(
        self,
    ):
        self.assertIsInstance(
            field_operators.compute_sfield_gradient(
                sfield_3d=_make_constant_sfield(
                    value=1.0,
                ),
                field_name="grad_q",
                latex_label=r"\nabla q",
            ),
            field_models.VectorField_3D,
        )

    def test_gradient_result_has_same_domain(
        self,
    ):
        sfield = _make_constant_sfield(value=1.0)
        self.assertEqual(
            field_operators.compute_sfield_gradient(
                sfield_3d=sfield,
                field_name="grad_q",
                latex_label=r"\nabla q",
            ).domain,
            sfield.domain,
        )

    def test_gradient_result_has_same_resolution(
        self,
    ):
        sfield = _make_constant_sfield(value=1.0)
        self.assertEqual(
            field_operators.compute_sfield_gradient(
                sfield_3d=sfield,
                field_name="grad_q",
                latex_label=r"\nabla q",
            ).fdata.sdims_shape,
            sfield.fdata.shape,
        )

    def test_gradient_preserves_sim_time(
        self,
    ):
        sfield = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=numpy.ones(_RESOLUTION),
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
            field_name="q",
            latex_label="q",
            sim_time=2.5,
        )
        vfield_grad = field_operators.compute_sfield_gradient(
            sfield_3d=sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        assert vfield_grad.sim_time is not None
        self.assertAlmostEqual(
            vfield_grad.sim_time,
            2.5,
        )

    def test_gradient_output_buffer_reused_when_compatible(
        self,
    ):
        sfield = _make_constant_sfield(value=1.0)
        array = numpy.empty((3, ) + _RESOLUTION)
        vfield_grad = field_operators.compute_sfield_gradient(
            sfield_3d=sfield,
            out_varray_3d=array,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        self.assertTrue(
            numpy.shares_memory(
                vfield_grad.fdata.farray,
                array,
            ),
        )


class TestVectorFieldMagnitude(unittest.TestCase):

    def test_magnitude_returns_scalar_field(
        self,
    ):
        self.assertIsInstance(
            field_operators.compute_vfield_magnitude(
                vfield_3d=_make_constant_vfield(
                    value_in_x0=1.0,
                    value_in_x1=0.0,
                    value_in_x2=0.0,
                ),
                field_name="q_magnitude",
                latex_label=r"|\vec{q}|",
            ),
            field_models.ScalarField_3D,
        )

    def test_magnitude_result_has_same_domain(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertEqual(
            field_operators.compute_vfield_magnitude(
                vfield_3d=vfield,
                field_name="q_magnitude",
                latex_label=r"|\vec{q}|",
            ).domain,
            vfield.domain,
        )


class TestVectorFieldDotProduct(unittest.TestCase):

    def test_dot_product_returns_scalar_field(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertIsInstance(
            field_operators.compute_vfield_dot_product(
                f_vfield_3d=vfield,
                g_vfield_3d=vfield,
                field_name="dot_product",
                latex_label=r"\vec{q}_a\cdot\vec{q}_b",
            ),
            field_models.ScalarField_3D,
        )

    def test_dot_product_domain_mismatch_raises(
        self,
    ):
        vfield_a = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
            resolution=(4, 4, 4),
        )
        vfield_b = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
            resolution=(4, 4, 4),
            domain_bounds=(_DOUBLE_BOUNDS, _DOUBLE_BOUNDS, _DOUBLE_BOUNDS),
        )
        with self.assertRaises(ValueError):
            field_operators.compute_vfield_dot_product(
                f_vfield_3d=vfield_a,
                g_vfield_3d=vfield_b,
                field_name="dot_product",
                latex_label=r"\vec{q}_a\cdot\vec{q}_b",
            )


class TestVectorFieldCrossProduct(unittest.TestCase):

    def test_cross_product_returns_vector_field(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertIsInstance(
            field_operators.compute_vfield_cross_product(
                f_vfield_3d=vfield,
                g_vfield_3d=vfield,
                field_name="cross_product",
                latex_label=r"\vec{q}_a\times\vec{q}_b",
            ),
            field_models.VectorField_3D,
        )

    def test_cross_product_output_buffer_reused_when_compatible(
        self,
    ):
        vfield_x0 = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        vfield_x1 = _make_constant_vfield(
            value_in_x0=0.0,
            value_in_x1=1.0,
            value_in_x2=0.0,
        )
        array = numpy.empty((3, ) + _RESOLUTION)
        result = field_operators.compute_vfield_cross_product(
            f_vfield_3d=vfield_x0,
            g_vfield_3d=vfield_x1,
            out_varray_3d=array,
            field_name="cross_product",
            latex_label=r"\vec{q}_a\times\vec{q}_b",
        )
        self.assertTrue(
            numpy.shares_memory(
                result.fdata.farray,
                array,
            ),
        )


class TestVectorFieldDivergence(unittest.TestCase):

    def test_divergence_returns_scalar_field(
        self,
    ):
        self.assertIsInstance(
            field_operators.compute_vfield_divergence(
                vfield_3d=_make_constant_vfield(
                    value_in_x0=1.0,
                    value_in_x1=0.0,
                    value_in_x2=0.0,
                ),
                field_name="div_q",
                latex_label=r"\nabla\cdot\vec{q}",
            ),
            field_models.ScalarField_3D,
        )

    def test_divergence_result_has_same_domain(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertEqual(
            field_operators.compute_vfield_divergence(
                vfield_3d=vfield,
                field_name="div_q",
                latex_label=r"\nabla\cdot\vec{q}",
            ).domain,
            vfield.domain,
        )

    def test_divergence_result_has_same_resolution(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertEqual(
            field_operators.compute_vfield_divergence(
                vfield_3d=vfield,
                field_name="div_q",
                latex_label=r"\nabla\cdot\vec{q}",
            ).fdata.shape,
            _RESOLUTION,
        )

    def test_divergence_preserves_sim_time(
        self,
    ):
        vfield = field_models.VectorField_3D.from_3d_varray(
            varray_3d=numpy.ones((3, ) + _RESOLUTION),
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
            field_name="q",
            latex_label=r"\vec{q}",
            sim_time=1.0,
        )
        sfield_div = field_operators.compute_vfield_divergence(
            vfield_3d=vfield,
            field_name="div_q",
            latex_label=r"\nabla\cdot\vec{q}",
        )
        assert sfield_div.sim_time is not None
        self.assertAlmostEqual(
            sfield_div.sim_time,
            1.0,
        )

    def test_divergence_output_buffer_reused_when_compatible(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        array = numpy.empty(_RESOLUTION)
        result = field_operators.compute_vfield_divergence(
            vfield_3d=vfield,
            out_sarray_3d=array,
            field_name="div_q",
            latex_label=r"\nabla\cdot\vec{q}",
        )
        self.assertTrue(
            numpy.shares_memory(
                result.fdata.farray,
                array,
            ),
        )


class TestVectorFieldCurl(unittest.TestCase):

    def test_curl_returns_vector_field(
        self,
    ):
        self.assertIsInstance(
            field_operators.compute_vfield_curl(
                vfield_3d=_make_constant_vfield(
                    value_in_x0=1.0,
                    value_in_x1=0.0,
                    value_in_x2=0.0,
                ),
                field_name="curl_q",
                latex_label=r"\nabla\times\vec{q}",
            ),
            field_models.VectorField_3D,
        )

    def test_curl_result_has_same_domain(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertEqual(
            field_operators.compute_vfield_curl(
                vfield_3d=vfield,
                field_name="curl_q",
                latex_label=r"\nabla\times\vec{q}",
            ).domain,
            vfield.domain,
        )

    def test_curl_result_has_same_resolution(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertEqual(
            field_operators.compute_vfield_curl(
                vfield_3d=vfield,
                field_name="curl_q",
                latex_label=r"\nabla\times\vec{q}",
            ).fdata.sdims_shape,
            _RESOLUTION,
        )

    def test_curl_preserves_sim_time(
        self,
    ):
        vfield = field_models.VectorField_3D.from_3d_varray(
            varray_3d=numpy.ones((3, ) + _RESOLUTION),
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
            field_name="q",
            latex_label=r"\vec{q}",
            sim_time=3.0,
        )
        vfield_curl = field_operators.compute_vfield_curl(
            vfield_3d=vfield,
            field_name="curl_q",
            latex_label=r"\nabla\times\vec{q}",
        )
        assert vfield_curl.sim_time is not None
        self.assertAlmostEqual(
            vfield_curl.sim_time,
            3.0,
        )

    def test_curl_output_buffer_reused_when_compatible(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        array = numpy.empty((3, ) + _RESOLUTION)
        result = field_operators.compute_vfield_curl(
            vfield_3d=vfield,
            out_varray_3d=array,
            field_name="curl_q",
            latex_label=r"\nabla\times\vec{q}",
        )
        self.assertTrue(
            numpy.shares_memory(
                result.fdata.farray,
                array,
            ),
        )


class TestVectorFieldGrad(unittest.TestCase):

    def test_grad_returns_rank2_tensor_field(
        self,
    ):
        self.assertIsInstance(
            field_operators.compute_vfield_gradient(
                vfield_3d=_make_constant_vfield(
                    value_in_x0=1.0,
                    value_in_x1=0.0,
                    value_in_x2=0.0,
                ),
                field_name="grad_q",
                latex_label=r"\nabla\vec{q}",
            ),
            field_models.RankTwoTensorField_3D,
        )

    def test_grad_result_has_same_domain(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertEqual(
            field_operators.compute_vfield_gradient(
                vfield_3d=vfield,
                field_name="grad_q",
                latex_label=r"\nabla\vec{q}",
            ).domain,
            vfield.domain,
        )

    def test_grad_result_has_expected_shape(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        self.assertEqual(
            field_operators.compute_vfield_gradient(
                vfield_3d=vfield,
                field_name="grad_q",
                latex_label=r"\nabla\vec{q}",
            ).fdata.shape,
            (3, 3) + _RESOLUTION,
        )

    def test_grad_of_constant_field_is_zero(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=2.0,
            value_in_x2=3.0,
        )
        grad_field = field_operators.compute_vfield_gradient(
            vfield_3d=vfield,
            field_name="grad_q",
            latex_label=r"\nabla\vec{q}",
        )
        numpy.testing.assert_allclose(
            grad_field.fdata.farray,
            numpy.zeros((3, 3) + _RESOLUTION),
            atol=1e-10,
        )

    def test_grad_preserves_sim_time(
        self,
    ):
        vfield = field_models.VectorField_3D.from_3d_varray(
            varray_3d=numpy.ones((3, ) + _RESOLUTION),
            uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
            field_name="q",
            latex_label=r"\vec{q}",
            sim_time=4.0,
        )
        grad_field = field_operators.compute_vfield_gradient(
            vfield_3d=vfield,
            field_name="grad_q",
            latex_label=r"\nabla\vec{q}",
        )
        assert grad_field.sim_time is not None
        self.assertAlmostEqual(
            grad_field.sim_time,
            4.0,
        )

    def test_grad_output_buffer_reused_when_compatible(
        self,
    ):
        vfield = _make_constant_vfield(
            value_in_x0=1.0,
            value_in_x1=0.0,
            value_in_x2=0.0,
        )
        array = numpy.empty((3, 3) + _RESOLUTION)
        result = field_operators.compute_vfield_gradient(
            vfield_3d=vfield,
            out_r2tarray_3d=array,
            field_name="grad_q",
            latex_label=r"\nabla\vec{q}",
        )
        self.assertTrue(
            numpy.shares_memory(
                result.fdata.farray,
                array,
            ),
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
