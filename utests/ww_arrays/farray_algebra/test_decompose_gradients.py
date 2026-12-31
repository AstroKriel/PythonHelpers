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
from jormi.ww_arrays.farray_algebra import decompose_gradients
from jormi.ww_arrays.uniform_grid.farrays_3d import decompose_farrays, farray_operators

_NUM_POINTS = 40
_SSHAPE = (_NUM_POINTS, )
_VSHAPE = (3, _NUM_POINTS)
_CELL_WIDTHS = (0.1, 0.2, 0.3)

##
## === HELPERS
##


def _circular_point_cloud() -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Return `b = (-y, x, 0)` at random points, its exact gradient `grad[j, i] = d_i b_j` and the cylindrical radius."""
    random_generator = numpy.random.default_rng(11)
    positions = random_generator.uniform(0.5, 2.0, size=(3, _NUM_POINTS))
    b_varray = numpy.stack([
        -positions[1],
        positions[0],
        numpy.zeros(_NUM_POINTS),
    ])
    grad_b_r2tarray = numpy.zeros((3, 3, _NUM_POINTS))
    grad_b_r2tarray[0, 1] = -1.0
    grad_b_r2tarray[1, 0] = 1.0
    radius_sarray = numpy.hypot(positions[0], positions[1])
    return b_varray, grad_b_r2tarray, radius_sarray


def _flatten_grid_varray(
    *,
    varray_3d: NDArray[Any],
) -> NDArray[Any]:
    return varray_3d.reshape(3, -1)


##
## === TEST SUITES
##


class TestDecompositionDataclasses(unittest.TestCase):

    def test_tnb_accepts_point_cloud_components(
        self,
    ) -> None:
        decompose_gradients.TNBDecomposedFArrays(
            tangent_uvarray=numpy.zeros(_VSHAPE),
            normal_uvarray=numpy.zeros(_VSHAPE),
            binormal_uvarray=numpy.zeros(_VSHAPE),
            curvature_sarray=numpy.zeros(_SSHAPE),
        )

    def test_tnb_rejects_mismatched_vector_shapes(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            decompose_gradients.TNBDecomposedFArrays(
                tangent_uvarray=numpy.zeros(_VSHAPE),
                normal_uvarray=numpy.zeros((3, _NUM_POINTS + 1)),
                binormal_uvarray=numpy.zeros(_VSHAPE),
                curvature_sarray=numpy.zeros(_SSHAPE),
            )

    def test_tnb_rejects_mismatched_curvature_shape(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            decompose_gradients.TNBDecomposedFArrays(
                tangent_uvarray=numpy.zeros(_VSHAPE),
                normal_uvarray=numpy.zeros(_VSHAPE),
                binormal_uvarray=numpy.zeros(_VSHAPE),
                curvature_sarray=numpy.zeros((_NUM_POINTS + 1, )),
            )

    def test_magnetic_curvature_rejects_mismatched_shapes(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            decompose_gradients.MagneticCurvatureFArrays(
                curvature_sarray=numpy.zeros(_SSHAPE),
                stretching_sarray=numpy.zeros((_NUM_POINTS + 1, )),
                compression_sarray=numpy.zeros(_SSHAPE),
            )

    def test_lorentz_rejects_mismatched_shapes(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            decompose_gradients.LorentzForceFArrays(
                lorentz_varray=numpy.zeros(_VSHAPE),
                tension_varray=numpy.zeros((3, _NUM_POINTS + 1)),
                grad_p_perp_varray=numpy.zeros(_VSHAPE),
            )

    def test_lorentz_rejects_non_varray(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            decompose_gradients.LorentzForceFArrays(
                lorentz_varray=numpy.zeros(_SSHAPE),
                tension_varray=numpy.zeros(_VSHAPE),
                grad_p_perp_varray=numpy.zeros(_VSHAPE),
            )


class TestCircularFieldOnPointCloud(unittest.TestCase):

    def test_tnb_recovers_circle_geometry(
        self,
    ) -> None:
        b_varray, grad_b_r2tarray, radius_sarray = _circular_point_cloud()
        tnb_farrays = decompose_gradients.compute_tnb_farrays(
            varray=b_varray,
            grad_r2tarray=grad_b_r2tarray,
        )
        inward_uvarray = numpy.stack(
            [
                -b_varray[1] / radius_sarray,
                b_varray[0] / radius_sarray,
                numpy.zeros(_NUM_POINTS),
            ],
        )
        expected_curvature_sarray = 1.0 / radius_sarray
        numpy.testing.assert_allclose(tnb_farrays.curvature_sarray, expected_curvature_sarray, rtol=1e-12)
        numpy.testing.assert_allclose(tnb_farrays.normal_uvarray, inward_uvarray, atol=1e-12)
        numpy.testing.assert_allclose(tnb_farrays.binormal_uvarray[2], 1.0, rtol=1e-12)

    def test_rigid_rotation_has_no_stretching_or_compression(
        self,
    ) -> None:
        b_varray, grad_b_r2tarray, _ = _circular_point_cloud()
        tnb_farrays = decompose_gradients.compute_tnb_farrays(
            varray=b_varray,
            grad_r2tarray=grad_b_r2tarray,
        )
        magnetic_curvature_farrays = decompose_gradients.compute_magnetic_curvature_farrays(
            tangent_uvarray=tnb_farrays.tangent_uvarray,
            normal_uvarray=tnb_farrays.normal_uvarray,
            grad_v_r2tarray=grad_b_r2tarray,
        )
        numpy.testing.assert_allclose(magnetic_curvature_farrays.stretching_sarray, 0.0, atol=1e-12)
        numpy.testing.assert_allclose(magnetic_curvature_farrays.curvature_sarray, 0.0, atol=1e-12)
        numpy.testing.assert_allclose(magnetic_curvature_farrays.compression_sarray, 0.0, atol=0)

    def test_rejects_gradient_on_other_locations(
        self,
    ) -> None:
        b_varray, _, _ = _circular_point_cloud()
        with self.assertRaises(ValueError):
            decompose_gradients.compute_tnb_farrays(
                varray=b_varray,
                grad_r2tarray=numpy.zeros((3, 3, _NUM_POINTS + 1)),
            )


class TestMatchesUniformGrid(unittest.TestCase):

    def test_flattened_grid_inputs_reproduce_grid_outputs(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(5)
        v_varray_3d = random_generator.standard_normal((3, 6, 5, 4))
        b_varray_3d = random_generator.standard_normal((3, 6, 5, 4))
        grad_b_r2tarray_3d = farray_operators.compute_varray_grad(
            varray_3d=b_varray_3d,
            cell_widths_3d=_CELL_WIDTHS,
        )
        grad_v_r2tarray_3d = farray_operators.compute_varray_grad(
            varray_3d=v_varray_3d,
            cell_widths_3d=_CELL_WIDTHS,
        )
        grid_tnb_farrays = decompose_farrays.compute_tnb_farrays(
            varray_3d=b_varray_3d,
            cell_widths_3d=_CELL_WIDTHS,
        )
        grid_stretching_sarray_3d = decompose_farrays.compute_stretching_farray(
            v_varray_3d=v_varray_3d,
            b_varray_3d=b_varray_3d,
            cell_widths_3d=_CELL_WIDTHS,
        )
        b_varray = _flatten_grid_varray(varray_3d=b_varray_3d)
        grad_b_r2tarray = grad_b_r2tarray_3d.reshape(3, 3, -1)
        grad_v_r2tarray = grad_v_r2tarray_3d.reshape(3, 3, -1)
        cloud_tnb_farrays = decompose_gradients.compute_tnb_farrays(
            varray=b_varray,
            grad_r2tarray=grad_b_r2tarray,
        )
        cloud_stretching_sarray = decompose_gradients.compute_stretching_farray(
            b_varray=b_varray,
            grad_v_r2tarray=grad_v_r2tarray,
        )
        grid_normal_uvarray = _flatten_grid_varray(varray_3d=grid_tnb_farrays.normal_uvarray)
        numpy.testing.assert_array_equal(
            cloud_tnb_farrays.normal_uvarray,
            grid_normal_uvarray,
        )
        numpy.testing.assert_array_equal(
            cloud_tnb_farrays.curvature_sarray,
            grid_tnb_farrays.curvature_sarray.reshape(-1),
        )
        numpy.testing.assert_array_equal(
            cloud_stretching_sarray,
            grid_stretching_sarray_3d.reshape(-1),
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
