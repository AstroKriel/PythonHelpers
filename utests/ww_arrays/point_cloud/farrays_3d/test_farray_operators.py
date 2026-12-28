## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest
import unittest.mock

## third-party
import numpy
from numpy.typing import NDArray

## personal
from heimdall import bounds_types

## local
from jormi.ww_arrays.point_cloud import search_neighbors
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators

##
## === HELPERS
##


def _make_cube_bounds(
    *,
    lower: float,
    upper: float,
) -> tuple[bounds_types.StrictlyIncreasingBounds, ...]:
    axis_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=lower,
        upper=upper,
    )
    return (axis_bounds, axis_bounds, axis_bounds)


_OPEN_PERIODICITY = (False, False, False)
_UNIT_CUBE_BOUNDS = _make_cube_bounds(
    lower=0.0,
    upper=1.0,
)
_UNEQUAL_DOMAIN_BOUNDS = (
    bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=2.0,
    ),
    bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    ),
    bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=0.5,
    ),
)


def _generate_scattered_positions(
    *,
    num_points: int,
    random_generator: numpy.random.Generator,
    domain_size: float = 1.0,
) -> NDArray[numpy.float64]:
    return random_generator.uniform(
        0.0,
        domain_size,
        size=(3, num_points),
    )


def _generate_clustered_positions(
    *,
    num_points_dense: int,
    num_points_sparse: int,
    random_generator: numpy.random.Generator,
) -> NDArray[numpy.float64]:
    """
    Two length scales in one point cloud: a tight cluster plus a sparse halo.

    Mirrors the orders-of-magnitude cell-size contrast between the dense Arepo
    disc and the diffuse CGM that motivated the WLS gradient in the first place.
    """
    dense_positions = random_generator.uniform(
        0.0,
        0.01,
        size=(3, num_points_dense),
    )
    sparse_positions = random_generator.uniform(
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
        random_generator =numpy.random.default_rng(seed=0)
        positions = _generate_scattered_positions(
            num_points=200,
            random_generator=random_generator,
        )
        coeffs = numpy.array([2.0, -3.0, 0.5])
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=coeffs,
            offset=7.0,
        )
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=20,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        self.assertEqual(
            grad_farray.shape,
            (3, 200),
        )
        expected = numpy.tile(
            coeffs[:, numpy.newaxis],
            (1, 200),
        )
        numpy.testing.assert_allclose(
            grad_farray,
            expected,
            atol=1e-8,
        )

    def test_recovers_constant_gradient_on_clustered_points(
        self,
    ):
        """Point spacing spans orders of magnitude; WLS must stay exact regardless."""
        random_generator =numpy.random.default_rng(seed=1)
        positions = _generate_clustered_positions(
            num_points_dense=100,
            num_points_sparse=100,
            random_generator=random_generator,
        )
        coeffs = numpy.array([1.0, 1.0, 1.0])
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=coeffs,
            offset=0.0,
        )
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_make_cube_bounds(
                    lower=-5.0,
                    upper=5.0,
            ),
            ),
            k_neighbors=20,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        expected = numpy.tile(
            coeffs[:, numpy.newaxis],
            (1, positions.shape[1]),
        )
        numpy.testing.assert_allclose(
            grad_farray,
            expected,
            atol=1e-6,
        )


class TestComputeVarrayGrad_LinearField(unittest.TestCase):

    def test_recovers_constant_jacobian_on_scattered_points(
        self,
    ):
        random_generator =numpy.random.default_rng(seed=2)
        positions = _generate_scattered_positions(
            num_points=200,
            random_generator=random_generator,
        )
        coeff_matrix = random_generator.uniform(
            -2.0,
            2.0,
            size=(3, 3),
        )
        offset = random_generator.uniform(
            -1.0,
            1.0,
            size=3,
        )
        values = _evaluate_linear_varray(
            positions=positions,
            coeff_matrix=coeff_matrix,
            offset=offset,
        )
        wls_gradient_farrays = farray_operators.compute_varray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=20,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        self.assertEqual(
            grad_farray.shape,
            (3, 3, 200),
        )
        expected = numpy.tile(
            coeff_matrix[:, :, numpy.newaxis],
            (1, 1, 200),
        )
        numpy.testing.assert_allclose(
            grad_farray,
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
        random_generator =numpy.random.default_rng(seed=42)
        positions = _generate_scattered_positions(
            num_points=200,
            random_generator=random_generator,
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
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=20,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        self.assertGreater(
            numpy.linalg.norm(grad_farray[:, 5]),
            1e6,
        )

    def test_floor_recovers_clean_neighbours_gradient(
        self,
    ):
        """The floor should let cell 5, whose own data is clean, recover its true gradient."""
        positions, values, coeffs = self._generate_field_with_coincident_pair()
        min_distances = numpy.full(positions.shape[1], 0.01)
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=20,
            min_distances=min_distances,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        numpy.testing.assert_allclose(
            grad_farray[:, 5],
            coeffs,
            atol=1e-2,
        )
        ## the duplicate's own gradient is not required to recover `coeffs` (its own value
        ## really is anomalous relative to its neighbours), but must stay bounded, not explode
        self.assertLess(
            numpy.linalg.norm(grad_farray[:, -1]),
            1e4,
        )

    def test_floored_cells_are_only_the_coincident_pair(
        self,
    ):
        positions, _values, _coeffs = self._generate_field_with_coincident_pair()
        min_distances = numpy.full(positions.shape[1], 0.01)
        floor_mask = farray_operators.find_floored_cells(
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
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
        omitted_wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=20,
        )
        omitted_grad_farray = omitted_wls_gradient_farrays.grad_farray
        explicit_none_wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=20,
            min_distances=None,
        )
        explicit_none_grad_farray = explicit_none_wls_gradient_farrays.grad_farray
        numpy.testing.assert_array_equal(
            omitted_grad_farray,
            explicit_none_grad_farray,
        )


class TestGradientWLS_Parameters(unittest.TestCase):

    def test_default_k_neighbors_and_weight_power(
        self,
    ):
        random_generator =numpy.random.default_rng(seed=3)
        positions = _generate_scattered_positions(
            num_points=50,
            random_generator=random_generator,
        )
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=numpy.array([1.0, 0.0, 0.0]),
            offset=0.0,
        )
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
        )
        grad_farray = wls_gradient_farrays.grad_farray
        self.assertEqual(
            grad_farray.shape,
            (3, 50),
        )

    def test_smaller_k_neighbors_still_exact_for_linear_field(
        self,
    ):
        random_generator =numpy.random.default_rng(seed=4)
        positions = _generate_scattered_positions(
            num_points=50,
            random_generator=random_generator,
        )
        coeffs = numpy.array([0.0, 4.0, -1.0])
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=coeffs,
            offset=0.0,
        )
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=10,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        expected = numpy.tile(
            coeffs[:, numpy.newaxis],
            (1, 50),
        )
        numpy.testing.assert_allclose(
            grad_farray,
            expected,
            atol=1e-6,
        )

    def test_positions_with_cells_first_are_rejected(
        self,
    ):
        """Positions must be components first; a (num_cells, 3) array is the old layout."""
        random_generator =numpy.random.default_rng(seed=5)
        positions = _generate_scattered_positions(
            num_points=50,
            random_generator=random_generator,
        )
        values = _evaluate_linear_sarray(
            positions=positions,
            coeffs=numpy.array([1.0, 0.0, 0.0]),
            offset=0.0,
        )
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                values,
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=positions.T,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
            )


class TestGradientWLS_PeriodicDomain(unittest.TestCase):
    """
    In a periodic domain a point next to a face has neighbours just across it, at a short
    separation; an open domain gives the same point a one-sided stencil.
    """

    def _measure_face_and_interior_errors(
        self,
        *,
        periodicity: tuple[bool, ...],
    ) -> tuple[float, float]:
        """RMS error of `d_x sin(2 pi x)` next to the x faces and in the middle of the domain."""
        random_generator =numpy.random.default_rng(seed=7)
        positions = _generate_scattered_positions(
            num_points=4000,
            random_generator=random_generator,
        )
        values = numpy.sin(2.0 * numpy.pi * positions[0])
        exact_x_gradient = 2.0 * numpy.pi * numpy.cos(2.0 * numpy.pi * positions[0])
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=periodicity,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            k_neighbors=20,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        squared_errors = (grad_farray[0] - exact_x_gradient)**2
        is_near_face = (positions[0] < 0.05) | (positions[0] > 0.95)
        is_interior = (positions[0] > 0.4) & (positions[0] < 0.6)
        face_rms_error = float(numpy.sqrt(numpy.mean(squared_errors[is_near_face])))
        interior_rms_error = float(numpy.sqrt(numpy.mean(squared_errors[is_interior])))
        return face_rms_error, interior_rms_error

    def _make_pair_with_background(
        self,
        *,
        pair_positions: NDArray[numpy.float64],
    ) -> NDArray[numpy.float64]:
        """Two points under test, plus background points far from both."""
        background_positions = numpy.array(
            [
                [0.5, 0.5, 0.3, 0.7],
                [0.5, 0.3, 0.5, 0.5],
                [0.3, 0.5, 0.5, 0.7],
            ],
        )
        return numpy.concatenate(
            [pair_positions, background_positions],
            axis=1,
        )

    def test_periodic_domain_is_as_accurate_at_the_faces_as_inside(
        self,
    ):
        face_rms_error, interior_rms_error = self._measure_face_and_interior_errors(
            periodicity=(True, True, True),
        )
        self.assertLess(
            face_rms_error,
            1.25 * interior_rms_error,
        )

    def test_open_domain_is_less_accurate_at_the_faces(
        self,
    ):
        """The same field and points with open axes; the faces lose accuracy, so the domain matters."""
        face_rms_error, interior_rms_error = self._measure_face_and_interior_errors(
            periodicity=_OPEN_PERIODICITY,
        )
        self.assertGreater(
            face_rms_error,
            1.5 * interior_rms_error,
        )

    def test_pair_across_a_periodic_face_are_close_neighbours(
        self,
    ):
        positions = self._make_pair_with_background(
            pair_positions=numpy.array(
                [
                    [0.001, 0.999],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ],
            ),
        )
        floor_mask = farray_operators.find_floored_cells(
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=(True, False, False),
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            min_distances=numpy.full(positions.shape[1], 0.01),
        )
        numpy.testing.assert_array_equal(
            numpy.where(floor_mask)[0],
            numpy.array([0, 1]),
        )

    def test_pair_across_an_open_face_are_far_apart(
        self,
    ):
        """Only the x axis is periodic, so a pair straddling the y faces stays a full domain length apart."""
        positions = self._make_pair_with_background(
            pair_positions=numpy.array(
                [
                    [0.5, 0.5],
                    [0.001, 0.999],
                    [0.5, 0.5],
                ],
            ),
        )
        floor_mask = farray_operators.find_floored_cells(
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=(True, False, False),
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            min_distances=numpy.full(positions.shape[1], 0.01),
        )
        self.assertFalse(numpy.any(floor_mask))

    def test_unequal_periodic_domain_is_as_accurate_at_the_z_faces_as_inside(
        self,
    ):
        """Each periodic axis repeats at its own length; z is the shortest, at 0.5."""
        random_generator =numpy.random.default_rng(seed=7)
        unit_positions = random_generator.uniform(
            0.0,
            1.0,
            size=(3, 4000),
        )
        axis_lengths = numpy.array([[2.0], [1.0], [0.5]])
        positions = unit_positions * axis_lengths
        wavenumber = 2.0 * numpy.pi / 0.5
        values = numpy.sin(wavenumber * positions[2])
        exact_z_gradient = wavenumber * numpy.cos(wavenumber * positions[2])
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=(True, True, True),
                domain_bounds=_UNEQUAL_DOMAIN_BOUNDS,
            ),
            k_neighbors=20,
        )
        grad_farray = wls_gradient_farrays.grad_farray
        squared_errors = (grad_farray[2] - exact_z_gradient)**2
        is_near_face = (positions[2] < 0.025) | (positions[2] > 0.475)
        is_interior = (positions[2] > 0.2) & (positions[2] < 0.3)
        face_rms_error = float(numpy.sqrt(numpy.mean(squared_errors[is_near_face])))
        interior_rms_error = float(numpy.sqrt(numpy.mean(squared_errors[is_interior])))
        self.assertLess(
            face_rms_error,
            1.25 * interior_rms_error,
        )

    def test_pairs_across_faces_of_unequal_axes_are_close_neighbours(
        self,
    ):
        """
        The z pair is 0.02 apart across a face of length 0.5 and the y pair is 0.3 apart across
        a face of length 1; using the x length of 2 for either axis would leave them unfloored.
        """
        positions = numpy.array(
            [
                [1.0, 1.0, 0.5, 0.5, 1.5],
                [0.5, 0.5, 0.05, 0.75, 0.5],
                [0.01, 0.49, 0.25, 0.25, 0.25],
            ],
        )
        min_distances = numpy.array([0.03, 0.03, 0.35, 0.35, 0.01])
        floor_mask = farray_operators.find_floored_cells(
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=(True, True, True),
                domain_bounds=_UNEQUAL_DOMAIN_BOUNDS,
            ),
            min_distances=min_distances,
        )
        floored_indices = numpy.where(floor_mask)[0]
        expected_indices = numpy.array([0, 1, 2, 3])
        numpy.testing.assert_array_equal(
            floored_indices,
            expected_indices,
        )

    def test_position_on_upper_face_of_periodic_axis_is_rejected(
        self,
    ):
        """A periodic axis covers [lower, upper); `upper` is the same place as `lower`."""
        positions = self._make_pair_with_background(
            pair_positions=numpy.array(
                [
                    [0.2, 1.0],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ],
            ),
        )
        with self.assertRaises(ValueError):
            farray_operators.find_floored_cells(
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=positions,
                    periodicity=(True, False, False),
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                min_distances=numpy.full(positions.shape[1], 0.01),
            )

    def test_position_on_upper_face_of_open_axis_is_accepted(
        self,
    ):
        positions = self._make_pair_with_background(
            pair_positions=numpy.array(
                [
                    [0.2, 1.0],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ],
            ),
        )
        floor_mask = farray_operators.find_floored_cells(
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
            min_distances=numpy.full(positions.shape[1], 0.01),
        )
        self.assertFalse(numpy.any(floor_mask))

    def test_position_outside_open_axis_is_rejected(
        self,
    ):
        positions = self._make_pair_with_background(
            pair_positions=numpy.array(
                [
                    [0.2, 1.5],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ],
            ),
        )
        with self.assertRaises(ValueError):
            farray_operators.find_floored_cells(
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                min_distances=numpy.full(positions.shape[1], 0.01),
            )

    def test_periodicity_with_two_axes_is_rejected(
        self,
    ):
        positions = self._make_pair_with_background(
            pair_positions=numpy.array(
                [
                    [0.2, 0.8],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ],
            ),
        )
        with self.assertRaises(ValueError):
            farray_operators.find_floored_cells(
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=positions,
                    periodicity=(True, True),
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                min_distances=numpy.full(positions.shape[1], 0.01),
            )


class TestGradientWLS_InputChecks(unittest.TestCase):

    def setUp(
        self,
    ) -> None:
        random_generator =numpy.random.default_rng(seed=6)
        self.positions = _generate_scattered_positions(
            num_points=30,
            random_generator=random_generator,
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
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
            )

    def test_varray_with_extra_cells_is_rejected(
        self,
    ) -> None:
        varray = numpy.tile(self.sarray, (3, 2))
        with self.assertRaises(ValueError):
            farray_operators.compute_varray_grad(
                varray,
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
            )

    def test_varray_with_two_components_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_varray_grad(
                self.positions[:2],
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
            )

    def test_2d_sarray_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.positions,
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
            )

    def test_too_few_neighbours_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                k_neighbors=9,
            )

    def test_neighbours_at_or_above_num_cells_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                k_neighbors=30,
            )

    def test_nonfinite_weight_power_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                weight_power=numpy.inf,
            )

    def test_min_distances_with_wrong_shape_is_rejected(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.compute_sarray_grad(
                self.sarray,
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                min_distances=numpy.ones(29),
            )

    def test_find_floored_cells_rejects_wrong_min_distances_shape(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            farray_operators.find_floored_cells(
                neighbor_search=search_neighbors.NeighborSearch(
                    positions=self.positions,
                    periodicity=_OPEN_PERIODICITY,
                    domain_bounds=_UNIT_CUBE_BOUNDS,
                ),
                min_distances=numpy.ones(29),
            )


class TestGradientWLS_ErrorEstimate(unittest.TestCase):
    """
    The estimated error is the linear-fit gradient minus the quadratic-fit gradient. A quadratic
    fit is exact for a quadratic field, so there the estimate equals the true error.
    """

    def setUp(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=11)
        self.positions = _generate_scattered_positions(
            num_points=400,
            random_generator=random_generator,
        )
        self.neighbor_search = search_neighbors.NeighborSearch(
            positions=self.positions,
            periodicity=_OPEN_PERIODICITY,
            domain_bounds=_UNIT_CUBE_BOUNDS,
        )

    def test_estimate_equals_true_error_for_quadratic_field(
        self,
    ) -> None:
        second_derivatives = numpy.array([
            [2.0, 0.5, -1.0],
            [0.5, -3.0, 0.7],
            [-1.0, 0.7, 1.5],
        ])
        coeffs = numpy.array([1.0, -2.0, 0.5])
        values = 0.5 * numpy.einsum("in,ij,jn->n", self.positions, second_derivatives, self.positions)
        values = values + coeffs @ self.positions
        true_gradient = second_derivatives @ self.positions + coeffs[:, numpy.newaxis]
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=self.neighbor_search,
        )
        true_error = wls_gradient_farrays.grad_farray - true_gradient
        numpy.testing.assert_allclose(
            wls_gradient_farrays.estimated_error_farray,
            true_error,
            atol=1e-8,
        )
        self.assertLess(
            float(numpy.max(wls_gradient_farrays.unexplained_fraction_farray)),
            1e-12,
        )

    def test_linear_field_has_no_estimated_error(
        self,
    ) -> None:
        values = _evaluate_linear_sarray(
            positions=self.positions,
            coeffs=numpy.array([3.0, -1.0, 2.0]),
            offset=1.0,
        )
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=self.neighbor_search,
        )
        numpy.testing.assert_allclose(
            wls_gradient_farrays.estimated_error_farray,
            0.0,
            atol=1e-9,
        )

    def test_noise_reads_as_unexplained_and_a_smooth_field_does_not(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=12)
        noise_values = random_generator.normal(size=self.positions.shape[1])
        smooth_values = numpy.sin(2.0 * self.positions[0])
        noise_wls_gradient_farrays = farray_operators.compute_sarray_grad(
            noise_values,
            neighbor_search=self.neighbor_search,
        )
        smooth_wls_gradient_farrays = farray_operators.compute_sarray_grad(
            smooth_values,
            neighbor_search=self.neighbor_search,
        )
        self.assertGreater(
            float(numpy.median(noise_wls_gradient_farrays.unexplained_fraction_farray)),
            0.3,
        )
        self.assertLess(
            float(numpy.median(smooth_wls_gradient_farrays.unexplained_fraction_farray)),
            0.01,
        )

    def test_unexplained_fraction_lies_between_zero_and_one(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=13)
        noise_values = random_generator.normal(size=self.positions.shape[1])
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            noise_values,
            neighbor_search=self.neighbor_search,
        )
        self.assertGreaterEqual(float(numpy.min(wls_gradient_farrays.unexplained_fraction_farray)), 0.0)
        self.assertLessEqual(float(numpy.max(wls_gradient_farrays.unexplained_fraction_farray)), 1.0)

    def test_find_unexplained_cells_flags_noise_and_not_a_smooth_field(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=14)
        noise_values = random_generator.normal(size=self.positions.shape[1])
        smooth_values = numpy.sin(2.0 * self.positions[0])
        noise_wls_gradient_farrays = farray_operators.compute_sarray_grad(
            noise_values,
            neighbor_search=self.neighbor_search,
        )
        smooth_wls_gradient_farrays = farray_operators.compute_sarray_grad(
            smooth_values,
            neighbor_search=self.neighbor_search,
        )
        noise_cell_is_unexplained = farray_operators.find_unexplained_cells(noise_wls_gradient_farrays)
        smooth_cell_is_unexplained = farray_operators.find_unexplained_cells(smooth_wls_gradient_farrays)
        self.assertGreater(float(numpy.mean(noise_cell_is_unexplained)), 0.9)
        self.assertFalse(bool(numpy.any(smooth_cell_is_unexplained)))

    def test_vector_result_shapes(
        self,
    ) -> None:
        varray = numpy.stack([self.positions[1], self.positions[2]**2, self.positions[0]])
        wls_gradient_farrays = farray_operators.compute_varray_grad(
            varray,
            neighbor_search=self.neighbor_search,
        )
        self.assertEqual(
            wls_gradient_farrays.grad_farray.shape,
            (3, 3, 400),
        )
        self.assertEqual(
            wls_gradient_farrays.estimated_error_farray.shape,
            (3, 3, 400),
        )
        self.assertEqual(
            wls_gradient_farrays.unexplained_fraction_farray.shape,
            (3, 400),
        )

    def test_mismatched_shapes_raise(
        self,
    ) -> None:
        grad_farray = numpy.zeros((3, 3, 400))
        with self.assertRaises(ValueError):
            farray_operators.WLSGradientFArrays(
                grad_farray=grad_farray,
                estimated_error_farray=numpy.zeros((3, 400)),
                unexplained_fraction_farray=numpy.zeros((3, 400)),
            )
        with self.assertRaises(ValueError):
            farray_operators.WLSGradientFArrays(
                grad_farray=grad_farray,
                estimated_error_farray=numpy.zeros((3, 3, 400)),
                unexplained_fraction_farray=numpy.zeros((400, )),
            )

    def test_fitting_in_chunks_does_not_change_the_result(
        self,
    ) -> None:
        values = numpy.sin(3.0 * self.positions[0]) * numpy.cos(2.0 * self.positions[1])
        whole_wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=self.neighbor_search,
        )
        with unittest.mock.patch.object(farray_operators, "_CELLS_PER_CHUNK", 7):
            chunked_wls_gradient_farrays = farray_operators.compute_sarray_grad(
                values,
                neighbor_search=self.neighbor_search,
            )
        numpy.testing.assert_array_equal(
            chunked_wls_gradient_farrays.grad_farray,
            whole_wls_gradient_farrays.grad_farray,
        )
        numpy.testing.assert_array_equal(
            chunked_wls_gradient_farrays.estimated_error_farray,
            whole_wls_gradient_farrays.estimated_error_farray,
        )
        numpy.testing.assert_array_equal(
            chunked_wls_gradient_farrays.unexplained_fraction_farray,
            whole_wls_gradient_farrays.unexplained_fraction_farray,
        )

    def test_exactly_coincident_cells_give_finite_results(
        self,
    ) -> None:
        positions = numpy.concatenate([self.positions, self.positions[:, :1]], axis=1)
        values = numpy.sin(2.0 * positions[0])
        wls_gradient_farrays = farray_operators.compute_sarray_grad(
            values,
            neighbor_search=search_neighbors.NeighborSearch(
                positions=positions,
                periodicity=_OPEN_PERIODICITY,
                domain_bounds=_UNIT_CUBE_BOUNDS,
            ),
        )
        self.assertTrue(bool(numpy.all(numpy.isfinite(wls_gradient_farrays.grad_farray))))
        self.assertTrue(bool(numpy.all(numpy.isfinite(wls_gradient_farrays.estimated_error_farray))))
        self.assertTrue(bool(numpy.all(numpy.isfinite(wls_gradient_farrays.unexplained_fraction_farray))))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
