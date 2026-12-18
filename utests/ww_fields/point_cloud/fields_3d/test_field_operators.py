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
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_fields.point_cloud.fields_3d import (
    domain_models,
    field_models,
    field_operators,
)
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
) -> domain_models.PointCloudDomain_3D:
    random_generator =numpy.random.default_rng(seed=0)
    positions = random_generator.uniform(
        0.0,
        1.0,
        size=(3, _NUM_CELLS),
    )
    return domain_models.PointCloudDomain_3D(
        periodicity=periodicity,
        domain_bounds=_DOMAIN_BOUNDS,
        positions=positions,
    )


def _make_sfield(
    *,
    point_cloud_domain: domain_models.PointCloudDomain_3D,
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


def _make_vfield(
    *,
    point_cloud_domain: domain_models.PointCloudDomain_3D,
    varray_pointcloud: NDArray[Any],
    sim_time: float | None = None,
) -> field_models.VectorField_PointCloud:
    return field_models.VectorField_PointCloud.from_pointcloud_varray(
        varray_pointcloud=varray_pointcloud,
        point_cloud_domain=point_cloud_domain,
        field_name="v",
        latex_label=r"\vec{v}",
        sim_time=sim_time,
    )


##
## === TEST SUITES
##


class TestScalarFieldGradient(unittest.TestCase):


    def test_gradient_returns_fields_on_the_same_domain(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(periodicity=(False, False, False))
        sfield = _make_sfield(
            point_cloud_domain=point_cloud_domain,
            sarray_pointcloud=numpy.ones(_NUM_CELLS),
        )
        sfield_gradient = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        self.assertIsInstance(
            sfield_gradient.gradient,
            field_models.VectorField_PointCloud,
        )
        self.assertIsInstance(
            sfield_gradient.estimated_error,
            field_models.VectorField_PointCloud,
        )
        self.assertIsInstance(
            sfield_gradient.unexplained_fraction,
            field_models.ScalarField_PointCloud,
        )
        self.assertIs(
            sfield_gradient.gradient.domain,
            point_cloud_domain,
        )
        self.assertEqual(
            sfield_gradient.gradient.fdata.farray.shape,
            (3, _NUM_CELLS),
        )
        self.assertEqual(
            sfield_gradient.estimated_error.fdata.farray.shape,
            (3, _NUM_CELLS),
        )
        self.assertEqual(
            sfield_gradient.unexplained_fraction.fdata.farray.shape,
            (_NUM_CELLS, ),
        )

    def test_gradient_preserves_sim_time(
        self,
    ):
        sfield = _make_sfield(
            point_cloud_domain=_make_point_cloud_domain(periodicity=(False, False, False)),
            sarray_pointcloud=numpy.ones(_NUM_CELLS),
            sim_time=2.5,
        )
        sfield_gradient = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        sim_times = [
            sfield_gradient.gradient.sim_time,
            sfield_gradient.estimated_error.sim_time,
            sfield_gradient.unexplained_fraction.sim_time,
        ]
        self.assertEqual(
            sim_times,
            [2.5, 2.5, 2.5],
        )

    def test_error_fields_are_named_after_the_gradient(
        self,
    ):
        sfield = _make_sfield(
            point_cloud_domain=_make_point_cloud_domain(periodicity=(False, False, False)),
            sarray_pointcloud=numpy.ones(_NUM_CELLS),
        )
        sfield_gradient = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        self.assertEqual(
            sfield_gradient.estimated_error.field_name,
            "estimated_error_grad_q",
        )
        self.assertEqual(
            sfield_gradient.estimated_error.latex_label,
            r"\varepsilon^*\big[\nabla q\big]",
        )
        self.assertEqual(
            sfield_gradient.unexplained_fraction.field_name,
            "unexplained_fraction_grad_q",
        )
        self.assertEqual(
            sfield_gradient.unexplained_fraction.latex_label,
            r"\chi\big[\nabla q\big]",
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
        sfield_gradient = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
        )
        expected_grad_varray = numpy.broadcast_to(
            numpy.array([2.0, -3.0, 0.5])[:, numpy.newaxis],
            (3, _NUM_CELLS),
        )
        numpy.testing.assert_allclose(
            sfield_gradient.gradient.fdata.farray,
            expected_grad_varray,
            atol=1e-10,
        )

    def test_fields_match_the_array_level_gradient(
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
        sfield_gradient = field_operators.compute_sfield_gradient(
            sfield,
            field_name="grad_q",
            latex_label=r"\nabla q",
            k_neighbors=12,
        )
        expected_wls_gradient = farray_operators.compute_sarray_grad(
            sarray_pointcloud,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=periodicity,
                domain_bounds=_DOMAIN_BOUNDS,
            ),
            k_neighbors=12,
        )
        numpy.testing.assert_array_equal(
            sfield_gradient.gradient.fdata.farray,
            expected_wls_gradient.gradient,
        )
        numpy.testing.assert_array_equal(
            sfield_gradient.estimated_error.fdata.farray,
            expected_wls_gradient.estimated_error,
        )
        numpy.testing.assert_array_equal(
            sfield_gradient.unexplained_fraction.fdata.farray,
            expected_wls_gradient.unexplained_fraction,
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


class TestVectorFieldGradient(unittest.TestCase):

    def test_gradient_returns_fields_on_the_same_domain(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(periodicity=(False, False, False))
        vfield = _make_vfield(
            point_cloud_domain=point_cloud_domain,
            varray_pointcloud=numpy.ones((3, _NUM_CELLS)),
            sim_time=2.5,
        )
        vfield_gradient = field_operators.compute_vfield_gradient(
            vfield,
            field_name="grad_v",
            latex_label=r"\nabla \vec{v}",
        )
        self.assertIsInstance(
            vfield_gradient.gradient,
            field_models.RankTwoTensorField_PointCloud,
        )
        self.assertIsInstance(
            vfield_gradient.estimated_error,
            field_models.RankTwoTensorField_PointCloud,
        )
        self.assertIsInstance(
            vfield_gradient.unexplained_fraction,
            field_models.VectorField_PointCloud,
        )
        self.assertIs(
            vfield_gradient.gradient.domain,
            point_cloud_domain,
        )
        self.assertEqual(
            vfield_gradient.gradient.fdata.farray.shape,
            (3, 3, _NUM_CELLS),
        )
        self.assertEqual(
            vfield_gradient.estimated_error.fdata.farray.shape,
            (3, 3, _NUM_CELLS),
        )
        self.assertEqual(
            vfield_gradient.unexplained_fraction.fdata.farray.shape,
            (3, _NUM_CELLS),
        )
        sim_times = [
            vfield_gradient.gradient.sim_time,
            vfield_gradient.estimated_error.sim_time,
            vfield_gradient.unexplained_fraction.sim_time,
        ]
        self.assertEqual(
            sim_times,
            [2.5, 2.5, 2.5],
        )

    def test_gradient_of_linear_field_is_indexed_component_then_direction(
        self,
    ):
        point_cloud_domain = _make_point_cloud_domain(periodicity=(False, False, False))
        positions = point_cloud_domain.positions
        ## an asymmetric matrix, so a transposed result would not match
        linear_map = numpy.array(
            [
                [1.0, 2.0, 3.0],
                [-4.0, 5.0, -6.0],
                [7.0, -8.0, 9.0],
            ],
        )
        varray_pointcloud = linear_map @ positions
        vfield = _make_vfield(
            point_cloud_domain=point_cloud_domain,
            varray_pointcloud=varray_pointcloud,
        )
        vfield_gradient = field_operators.compute_vfield_gradient(
            vfield,
            field_name="grad_v",
            latex_label=r"\nabla \vec{v}",
        )
        expected_grad_r2tarray = numpy.broadcast_to(
            linear_map[:, :, numpy.newaxis],
            (3, 3, _NUM_CELLS),
        )
        numpy.testing.assert_allclose(
            vfield_gradient.gradient.fdata.farray,
            expected_grad_r2tarray,
            atol=1e-10,
        )

    def test_fields_match_the_array_level_gradient(
        self,
    ):
        periodicity = (True, True, True)
        point_cloud_domain = _make_point_cloud_domain(periodicity=periodicity)
        positions = point_cloud_domain.positions
        varray_pointcloud = numpy.sin(2.0 * numpy.pi * positions)
        vfield = _make_vfield(
            point_cloud_domain=point_cloud_domain,
            varray_pointcloud=varray_pointcloud,
        )
        vfield_gradient = field_operators.compute_vfield_gradient(
            vfield,
            field_name="grad_v",
            latex_label=r"\nabla \vec{v}",
            k_neighbors=12,
        )
        expected_wls_gradient = farray_operators.compute_varray_grad(
            varray_pointcloud,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=periodicity,
                domain_bounds=_DOMAIN_BOUNDS,
            ),
            k_neighbors=12,
        )
        numpy.testing.assert_array_equal(
            vfield_gradient.gradient.fdata.farray,
            expected_wls_gradient.gradient,
        )
        numpy.testing.assert_array_equal(
            vfield_gradient.estimated_error.fdata.farray,
            expected_wls_gradient.estimated_error,
        )
        numpy.testing.assert_array_equal(
            vfield_gradient.unexplained_fraction.fdata.farray,
            expected_wls_gradient.unexplained_fraction,
        )

    def test_non_field_input_raises(
        self,
    ):
        with self.assertRaises(TypeError):
            field_operators.compute_vfield_gradient(
                numpy.ones((3, _NUM_CELLS)),  # pyright: ignore[reportArgumentType]
                field_name="grad_v",
                latex_label=r"\nabla \vec{v}",
            )



class TestRankTwoTensorField(unittest.TestCase):

    def test_wrong_shape_raises(
        self,
    ):
        with self.assertRaises(ValueError):
            field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
                r2tarray_pointcloud=numpy.ones((3, _NUM_CELLS)),
                point_cloud_domain=_make_point_cloud_domain(periodicity=(False, False, False)),
                field_name="t",
                latex_label="t",
            )

    def test_extract_returns_the_stored_array(
        self,
    ):
        r2tarray_pointcloud = numpy.ones((3, 3, _NUM_CELLS))
        r2tfield = field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
            r2tarray_pointcloud=r2tarray_pointcloud,
            point_cloud_domain=_make_point_cloud_domain(periodicity=(False, False, False)),
            field_name="t",
            latex_label="t",
        )
        self.assertIs(
            field_models.extract_pointcloud_r2tarray(r2tfield),
            r2tfield.fdata.farray,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
