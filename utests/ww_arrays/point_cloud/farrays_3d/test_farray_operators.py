## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators

##
## === HELPERS
##


def _generate_scattered_positions(
    *,
    num_points: int,
    rng: numpy.random.Generator,
    domain_size: float = 1.0,
) -> NDArray[numpy.float64]:
    return rng.uniform(
        0.0,
        domain_size,
        size=(3, num_points),
    )


def _generate_clustered_positions(
    *,
    num_points_dense: int,
    num_points_sparse: int,
    rng: numpy.random.Generator,
) -> NDArray[numpy.float64]:
    """
    Two length scales in one point cloud: a tight cluster plus a sparse halo.

    Mirrors the orders-of-magnitude cell-size contrast between the dense Arepo
    disc and the diffuse CGM that motivated the WLS gradient in the first place.
    """
    dense_positions = rng.uniform(
        0.0,
        0.01,
        size=(3, num_points_dense),
    )
    sparse_positions = rng.uniform(
        -5.0,
        5.0,
        size=(3, num_points_sparse),
    )
    return numpy.concatenate(
        [dense_positions, sparse_positions],
        axis=1,
    )


def _evaluate_linear_sarray(
    *,
    positions: NDArray[numpy.float64],
    coeffs: NDArray[numpy.float64],
    offset: float,
) -> NDArray[numpy.float64]:
    """f(x) = coeffs . x + offset; exact gradient is `coeffs` everywhere."""
    return coeffs @ positions + offset


def _evaluate_linear_varray(
    *,
    positions: NDArray[numpy.float64],
    coeff_matrix: NDArray[numpy.float64],
    offset: NDArray[numpy.float64],
) -> NDArray[numpy.float64]:
    """v_j(x) = coeff_matrix[j] . x + offset[j]; exact `d_i v_j` is `coeff_matrix[j, i]` everywhere."""
    return coeff_matrix @ positions + offset[:, numpy.newaxis]


##
## === TEST SUITES
##


class TestComputeSarrayGrad_LinearField(unittest.TestCase):
    """
    WLS fits a local linear model, so it is exact for a genuinely linear field,
    regardless of point layout. This isolates implementation bugs (sign errors,
    transposed axes, wrong weighting) from ordinary approximation error.
    """

    def test_recovers_constant_gradient_on_scattered_points(
        self,
    ):
        rng = numpy.random.default_rng(seed=0)
        positions = _generate_scattered_positions(
            num_points=200,
            rng=rng,
        )
        coeffs = numpy.array([2.0, -3.0, 0.5])
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=coeffs,
            offset=7.0,
        )
        gradient = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
            k_neighbors=20,
        )
        self.assertEqual(
            gradient.shape,
            (3, 200),
        )
        expected = numpy.tile(
            coeffs[:, numpy.newaxis],
            (1, 200),
        )
        numpy.testing.assert_allclose(
            gradient,
            expected,
            atol=1e-8,
        )

    def test_recovers_constant_gradient_on_clustered_points(
        self,
    ):
        """Point spacing spans orders of magnitude; WLS must stay exact regardless."""
        rng = numpy.random.default_rng(seed=1)
        positions = _generate_clustered_positions(
            num_points_dense=100,
            num_points_sparse=100,
            rng=rng,
        )
        coeffs = numpy.array([1.0, 1.0, 1.0])
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=coeffs,
            offset=0.0,
        )
        gradient = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
            k_neighbors=20,
        )
        expected = numpy.tile(
            coeffs[:, numpy.newaxis],
            (1, positions.shape[1]),
        )
        numpy.testing.assert_allclose(
            gradient,
            expected,
            atol=1e-6,
        )


class TestComputeVarrayGrad_LinearField(unittest.TestCase):

    def test_recovers_constant_jacobian_on_scattered_points(
        self,
    ):
        rng = numpy.random.default_rng(seed=2)
        positions = _generate_scattered_positions(
            num_points=200,
            rng=rng,
        )
        coeff_matrix = rng.uniform(
            -2.0,
            2.0,
            size=(3, 3),
        )
        offset = rng.uniform(
            -1.0,
            1.0,
            size=3,
        )
        values = _evaluate_linear_varray(
            positions=positions,
            coeff_matrix=coeff_matrix,
            offset=offset,
        )
        gradient = farray_operators.compute_varray_grad(
            values,
            positions=positions,
            k_neighbors=20,
        )
        self.assertEqual(
            gradient.shape,
            (3, 3, 200),
        )
        expected = numpy.tile(
            coeff_matrix[:, :, numpy.newaxis],
            (1, 1, 200),
        )
        numpy.testing.assert_allclose(
            gradient,
            expected,
            atol=1e-8,
        )


class TestGradientWLS_DistanceFloor(unittest.TestCase):
    """
    Two (near-)coincident points make `1/d^weight_power` blow up: a modest value
    difference over a near-zero separation reads as an enormous gradient. This
    mirrors real Arepo cells found at essentially coincident centroids with
    genuinely different velocities (see `<project-notes>/research/lead-author/
    kriel-whittingham-galactic-dynamos/threads/dynamo-gradients/README.md`).
    """

    def _generate_field_with_coincident_pair(
        self,
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64], NDArray[numpy.float64]]:
        rng = numpy.random.default_rng(seed=42)
        positions = _generate_scattered_positions(
            num_points=200,
            rng=rng,
        )
        coeffs = numpy.array([2.0, -3.0, 0.5])
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=coeffs,
            offset=7.0,
        )
        ## a near-duplicate of point 5 with a value inconsistent with the smooth field,
        ## mimicking two distinct Arepo cells that happen to sit at the same position
        duplicate_position = positions[:, 5] + 1e-10
        duplicate_value = values[5] + 500.0
        positions_with_duplicate = numpy.concatenate(
            [positions, duplicate_position[:, numpy.newaxis]],
            axis=1,
        )
        values_with_duplicate = numpy.concatenate(
            [values, [duplicate_value]],
        )
        return positions_with_duplicate, values_with_duplicate, coeffs

    def test_coincident_pair_explodes_without_floor(
        self,
    ):
        positions, values, _coeffs = self._generate_field_with_coincident_pair()
        gradient = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
            k_neighbors=20,
        )
        self.assertGreater(
            numpy.linalg.norm(gradient[:, 5]),
            1e6,
        )

    def test_floor_recovers_clean_neighbours_gradient(
        self,
    ):
        """The floor should let cell 5, whose own data is clean, recover its true gradient."""
        positions, values, coeffs = self._generate_field_with_coincident_pair()
        min_distances = numpy.full(positions.shape[1], 0.01)
        gradient = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
            k_neighbors=20,
            min_distances=min_distances,
        )
        numpy.testing.assert_allclose(
            gradient[:, 5],
            coeffs,
            atol=1e-2,
        )
        ## the duplicate's own gradient is not required to recover `coeffs` (its own value
        ## really is anomalous relative to its neighbours), but must stay bounded, not explode
        self.assertLess(
            numpy.linalg.norm(gradient[:, -1]),
            1e4,
        )

    def test_floored_cells_are_only_the_coincident_pair(
        self,
    ):
        positions, _values, _coeffs = self._generate_field_with_coincident_pair()
        min_distances = numpy.full(positions.shape[1], 0.01)
        floor_mask = farray_operators.find_floored_cells(
            positions=positions,
            min_distances=min_distances,
        )
        self.assertEqual(
            floor_mask.shape,
            (positions.shape[1],),
        )
        numpy.testing.assert_array_equal(
            numpy.where(floor_mask)[0],
            numpy.array([5, positions.shape[1] - 1]),
        )

    def test_none_min_distances_matches_no_floor_argument(
        self,
    ):
        """Passing `min_distances=None` explicitly must be identical to omitting it."""
        positions, values, _coeffs = self._generate_field_with_coincident_pair()
        gradient_omitted = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
            k_neighbors=20,
        )
        gradient_explicit_none = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
            k_neighbors=20,
            min_distances=None,
        )
        numpy.testing.assert_array_equal(
            gradient_omitted,
            gradient_explicit_none,
        )


class TestGradientWLS_Parameters(unittest.TestCase):

    def test_default_k_neighbors_and_weight_power(
        self,
    ):
        rng = numpy.random.default_rng(seed=3)
        positions = _generate_scattered_positions(
            num_points=50,
            rng=rng,
        )
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=numpy.array([1.0, 0.0, 0.0]),
            offset=0.0,
        )
        gradient = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
        )
        self.assertEqual(
            gradient.shape,
            (3, 50),
        )

    def test_smaller_k_neighbors_still_exact_for_linear_field(
        self,
    ):
        rng = numpy.random.default_rng(seed=4)
        positions = _generate_scattered_positions(
            num_points=50,
            rng=rng,
        )
        coeffs = numpy.array([0.0, 4.0, -1.0])
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=coeffs,
            offset=0.0,
        )
        gradient = farray_operators.compute_sarray_grad(
            values,
            positions=positions,
            k_neighbors=4,
        )
        expected = numpy.tile(
            coeffs[:, numpy.newaxis],
            (1, 50),
        )
        numpy.testing.assert_allclose(
            gradient,
            expected,
            atol=1e-6,
        )

    def test_positions_with_cells_first_are_rejected(
        self,
    ):
        """Positions must be components first; a (num_cells, 3) array is the old layout."""
        rng = numpy.random.default_rng(seed=5)
        positions = _generate_scattered_positions(
            num_points=50,
            rng=rng,
        )
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=numpy.array([1.0, 0.0, 0.0]),
            offset=0.0,
        )
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                values,
                positions=positions.T,
            )


class TestGradientWLS_InputChecks(unittest.TestCase):

    def setUp(
        self,
    ) -> None:
        rng = numpy.random.default_rng(seed=6)
        self.positions = _generate_scattered_positions(
            num_points=30,
            rng=rng,
        )
        self.sarray = _evaluate_linear_sarray(
            positions=self.positions,
            coeffs=numpy.array([1.0, 0.0, 0.0]),
            offset=0.0,
        )

    def test_sarray_with_extra_cells_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                numpy.concatenate([self.sarray, self.sarray]),
                positions=self.positions,
            )

    def test_varray_with_extra_cells_is_rejected(
        self,
    ) -> None:
        varray = numpy.tile(self.sarray, (3, 2))
        with self.assertRaises(ValueError):
            farray_operators.compute_varray_grad(
                varray,
                positions=self.positions,
            )

    def test_varray_with_two_components_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_varray_grad(
                self.positions[:2],
                positions=self.positions,
            )

    def test_2d_sarray_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.positions,
                positions=self.positions,
            )

    def test_too_few_neighbours_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                positions=self.positions,
                k_neighbors=2,
            )

    def test_neighbours_at_or_above_num_cells_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                positions=self.positions,
                k_neighbors=30,
            )

    def test_nonfinite_weight_power_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                positions=self.positions,
                weight_power=numpy.inf,
            )

    def test_min_distances_with_wrong_shape_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                positions=self.positions,
                min_distances=numpy.ones(29),
            )

    def test_find_floored_cells_rejects_wrong_min_distances_shape(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.find_floored_cells(
                positions=self.positions,
                min_distances=numpy.ones(29),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
