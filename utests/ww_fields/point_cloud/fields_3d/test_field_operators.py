## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_fields import _domain_models
from jormi.ww_fields.point_cloud.fields_3d import field_models, field_operators
from jormi.ww_types import bounds_types

##
## === HELPERS
##

_NUM_CELLS = 400
_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
_DOMAIN_BOUNDS = (_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS)


def _make_point_cloud_domain(
    *,
    periodicity: tuple[bool, bool, bool],
) -> _domain_models.PointCloudDomain:
    rng = numpy.random.default_rng(seed=0)
    positions = rng.uniform(
        0.0,
        1.0,
        size=(3, _NUM_CELLS),
    )
    return _domain_models.PointCloudDomain(
        num_sdims=3,
        periodicity=periodicity,
        domain_bounds=_DOMAIN_BOUNDS,
        positions=positions,
    )


def _make_sfield(
    *,
    point_cloud_domain: _domain_models.PointCloudDomain,
    sarray_pointcloud: NDArray[Any],
    sim_time: float | None = None,
) -> field_models.ScalarField_PointCloud:
    return field_models.ScalarField_PointCloud.from_pointcloud_sarray(
        sarray_pointcloud=sarray_pointcloud,
        point_cloud_domain=point_cloud_domain,
        field_name="q",
        latex_label="q",
        sim_time=sim_time,
    )


##
## === TEST SUITES
##


class TestScalarFieldGradient(unittest.TestCase):

    def test_gradient_returns_vector_field_on_the_same_domain(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(periodicity=(False, False, False))
        sfield = _make_sfield(
            point_cloud_domain=point_cloud_domain,
            sarray_pointcloud=numpy.ones(_NUM_CELLS),
        )
        vfield_grad = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        self.assertIsInstance(
            vfield_grad,
            field_models.VectorField_PointCloud,
        )
        self.assertIs(
            vfield_grad.domain,
            point_cloud_domain,
        )
        self.assertEqual(
            vfield_grad.fdata.farray.shape,
            (3, _NUM_CELLS),
        )

    def test_gradient_preserves_sim_time(
        self,
    ):
        sfield = _make_sfield(
            point_cloud_domain=_make_point_cloud_domain(periodicity=(False, False, False)),
            sarray_pointcloud=numpy.ones(_NUM_CELLS),
            sim_time=2.5,
        )
        vfield_grad = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        assert vfield_grad.sim_time is not None
        self.assertAlmostEqual(
            vfield_grad.sim_time,
            2.5,
        )

    def test_gradient_of_linear_field_is_recovered(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(periodicity=(False, False, False))
        positions = point_cloud_domain.positions
        sarray_pointcloud = 2.0 * positions[0] - 3.0 * positions[1] + 0.5 * positions[2]
        sfield = _make_sfield(
            point_cloud_domain=point_cloud_domain,
            sarray_pointcloud=sarray_pointcloud,
        )
        vfield_grad = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        expected_grad_varray = numpy.broadcast_to(
            numpy.array([2.0, -3.0, 0.5])[:, numpy.newaxis],
            (3, _NUM_CELLS),
        )
        numpy.testing.assert_allclose(
            vfield_grad.fdata.farray,
            expected_grad_varray,
            atol=1e-10,
        )

    def test_gradient_reads_periodicity_and_bounds_from_the_domain(
        self,
    ):
        periodicity = (True, True, True)
        point_cloud_domain = _make_point_cloud_domain(periodicity=periodicity)
        positions = point_cloud_domain.positions
        sarray_pointcloud = numpy.sin(2.0 * numpy.pi * positions[0])
        sfield = _make_sfield(
            point_cloud_domain=point_cloud_domain,
            sarray_pointcloud=sarray_pointcloud,
        )
        vfield_grad = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
            k_neighbors=12,
        )
        expected_grad_varray = farray_operators.compute_sarray_grad(
            sarray_pointcloud,
            positions=positions,
            periodicity=periodicity,
            domain_bounds=_DOMAIN_BOUNDS,
            k_neighbors=12,
        )
        numpy.testing.assert_array_equal(
            vfield_grad.fdata.farray,
            expected_grad_varray,
        )

    def test_non_field_input_raises(
        self,
    ):
        with self.assertRaises(TypeError):
            field_operators.compute_sfield_gradient(
                numpy.ones(_NUM_CELLS),  # pyright: ignore[reportArgumentType]
                field_name="grad_q",
                latex_label=r"\nabla q",
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
