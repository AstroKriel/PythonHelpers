## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

from numpy.typing import NDArray
from scipy import ndimage as scipy_ndimage

## personal
from heimdall import bounds_types
from vegtamr import lic

## local
from jormi.ww_fields.uniform_grid.fields_2d import (
    compute_lic,
    compute_spectra,
    domain_models,
    field_models,
)

##
## === HELPERS
##


def _make_domain(
    *,
    resolution: tuple[int, int],
    periodicity: tuple[bool, bool] = (True, True),
) -> domain_models.UniformGridDomain_2D:
    unit_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    return domain_models.UniformGridDomain_2D(
        periodicity=periodicity,
        resolution=resolution,
        domain_bounds=(unit_bounds, unit_bounds),
    )


def _make_vfield(
    *,
    varray_2d: NDArray[numpy.floating],
    periodicity: tuple[bool, bool] = (True, True),
) -> field_models.VectorField_2D:
    _, num_x0_cells, num_x1_cells = varray_2d.shape
    return field_models.VectorField_2D.from_2d_varray(
        varray_2d=varray_2d,
        uniform_grid_domain_2d=_make_domain(
            resolution=(num_x0_cells, num_x1_cells),
            periodicity=periodicity,
        ),
        field_name="magnetic",
        latex_label=r"\vec{b}",
        sim_time=1.5,
    )


def _make_smooth_varray(
    *,
    resolution: tuple[int, int],
) -> NDArray[numpy.floating]:
    """Make smoothed noise, with a correlation length of a few tens of cells at most."""
    random_generator = numpy.random.default_rng(seed=1)
    noise_varray = random_generator.normal(size=(2, *resolution))
    return scipy_ndimage.gaussian_filter(
        noise_varray,
        sigma=(0.0, 2.0, 2.0),
        mode="wrap",
    )


def _make_uniform_vfield(
    *,
    angle: float,
    resolution: tuple[int, int],
) -> field_models.VectorField_2D:
    """Make a field that points `angle` degrees above `x_0` everywhere."""
    angle_in_radians = numpy.radians(angle)
    varray_2d = numpy.ones((2, *resolution))
    varray_2d[0] *= numpy.cos(angle_in_radians)
    varray_2d[1] *= numpy.sin(angle_in_radians)
    return _make_vfield(varray_2d=varray_2d)


def _measure_line_angle(
    lic_sfield_2d: field_models.ScalarField_2D,
) -> float:
    """
    Measure the angle above `x_0`, in degrees from 0 to 180, along which the texture changes least.

    The grain of the texture is as wide as it is tall in cells, not in length, so the direction is measured in cells and
    then converted; measuring it in length would favour the axis with the wider cells.
    """
    lic_sarray_2d = field_models.extract_2d_sarray(lic_sfield_2d)
    x0_gradient, x1_gradient = numpy.gradient(lic_sarray_2d)
    gradient_product = numpy.mean(x0_gradient * x1_gradient)
    gradient_difference = numpy.mean(x0_gradient**2 - x1_gradient**2)
    steepest_angle = 0.5 * numpy.arctan2(2.0 * gradient_product, gradient_difference)
    line_angle_in_cells = steepest_angle + 0.5 * numpy.pi
    x0_cell_width, x1_cell_width = lic_sfield_2d.domain.cell_widths
    x0_offset = x0_cell_width * numpy.cos(line_angle_in_cells)
    x1_offset = x1_cell_width * numpy.sin(line_angle_in_cells)
    line_angle = numpy.arctan2(x1_offset, x0_offset)
    return float(numpy.degrees(line_angle)) % 180.0


##
## === TEST SUITE
##


class TestComputeLIC_LineDirection(unittest.TestCase):

    def _assert_lines_follow_field(
        self,
        *,
        resolution: tuple[int, int],
        tolerance: float,
    ) -> None:
        for angle in (20.0, 45.0, 70.0, 110.0):
            with self.subTest(angle=angle):
                vfield_2d = _make_uniform_vfield(
                    angle=angle,
                    resolution=resolution,
                )
                lic_sfield_2d = compute_lic.compute_lic_sfield(vfield_2d)
                line_angle = _measure_line_angle(lic_sfield_2d)
                self.assertAlmostEqual(line_angle, angle, delta=tolerance)

    def test_square_cells(
        self,
    ) -> None:
        self._assert_lines_follow_field(
            resolution=(256, 256),
            tolerance=5.0,
        )

    def test_cells_that_are_twice_as_long_along_one_axis(
        self,
    ) -> None:
        ## the lines are tilted by up to 21 degrees if the cell widths are ignored
        for resolution in ((128, 256), (256, 128)):
            with self.subTest(resolution=resolution):
                self._assert_lines_follow_field(
                    resolution=resolution,
                    tolerance=10.0,
                )


class TestComputeLIC_Field(unittest.TestCase):

    def setUp(
        self,
    ) -> None:
        self.varray_2d = _make_smooth_varray(resolution=(64, 96))

    def test_result_is_a_field_on_the_same_domain(
        self,
    ) -> None:
        vfield_2d = _make_vfield(varray_2d=self.varray_2d)
        lic_sfield_2d = compute_lic.compute_lic_sfield(vfield_2d)
        lic_sarray_2d = field_models.extract_2d_sarray(lic_sfield_2d)
        self.assertEqual(lic_sfield_2d.domain, vfield_2d.domain)
        self.assertEqual(lic_sfield_2d.field_name, "magnetic_lic")
        self.assertEqual(lic_sfield_2d.sim_time, 1.5)
        self.assertGreaterEqual(numpy.min(lic_sarray_2d), 0.0)
        self.assertLessEqual(numpy.max(lic_sarray_2d), 1.0)

    def test_multiple_sets_the_streamlength_in_correlation_lengths(
        self,
    ) -> None:
        num_cells = 64
        varray_2d = self.varray_2d[:, :, :num_cells]
        vfield_2d = _make_vfield(varray_2d=varray_2d)
        correlation_length = compute_spectra.compute_correlation_length(vfield_2d)
        for multiple in (0.5, 1, 1.5, 100.0):
            with self.subTest(multiple=multiple):
                stroke_length = multiple * correlation_length
                ## never longer than the domain
                expected_streamlength = min(num_cells, round(num_cells * stroke_length))
                expected_lic_sarray_2d = lic.compute_lic_with_postprocessing(
                    vfield=varray_2d,
                    streamlength=expected_streamlength,
                    filter_sigma=float(expected_streamlength),
                    data_format="xy",
                    verbose=False,
                )
                lic_sfield_2d = compute_lic.compute_lic_sfield(vfield_2d, stroke_multiple=multiple)
                lic_sarray_2d = field_models.extract_2d_sarray(lic_sfield_2d)
                numpy.testing.assert_array_equal(lic_sarray_2d, expected_lic_sarray_2d)

    def test_lines_wrap_only_if_both_axes_are_periodic(
        self,
    ) -> None:
        lic_sarrays_2d = {}
        for periodicity in ((True, True), (True, False), (False, True), (False, False)):
            vfield_2d = _make_vfield(
                varray_2d=self.varray_2d,
                periodicity=periodicity,
            )
            lic_sfield_2d = compute_lic.compute_lic_sfield(vfield_2d)
            lic_sarrays_2d[periodicity] = field_models.extract_2d_sarray(lic_sfield_2d)
        wrapped_lic_sarray_2d = lic_sarrays_2d[(True, True)]
        unwrapped_lic_sarray_2d = lic_sarrays_2d[(False, False)]
        for periodicity in ((True, False), (False, True)):
            with self.subTest(periodicity=periodicity):
                numpy.testing.assert_array_equal(lic_sarrays_2d[periodicity], unwrapped_lic_sarray_2d)
        lines_are_wrapped = not numpy.array_equal(wrapped_lic_sarray_2d, unwrapped_lic_sarray_2d)
        self.assertTrue(lines_are_wrapped)

    def test_lines_that_are_too_short_are_refused(
        self,
    ) -> None:
        vfield_2d = _make_vfield(varray_2d=self.varray_2d)
        with self.assertRaisesRegex(ValueError, "larger multiple"):
            compute_lic.compute_lic_sfield(vfield_2d, stroke_multiple=0.01)

    def test_multiple_that_is_not_positive_is_refused(
        self,
    ) -> None:
        vfield_2d = _make_vfield(varray_2d=self.varray_2d)
        for multiple in (0.0, -1.0):
            with self.subTest(multiple=multiple):
                with self.assertRaisesRegex(ValueError, "<stroke_multiple>"):
                    compute_lic.compute_lic_sfield(vfield_2d, stroke_multiple=multiple)

    def test_field_without_lines_is_refused(
        self,
    ) -> None:
        vfield_2d = _make_vfield(varray_2d=numpy.zeros((2, 32, 32)))
        with self.assertRaisesRegex(ValueError, "zero everywhere"):
            compute_lic.compute_lic_sfield(vfield_2d)

    def test_field_that_is_not_finite_is_refused(
        self,
    ) -> None:
        for bad_value in (numpy.nan, numpy.inf):
            with self.subTest(bad_value=bad_value):
                varray_2d = self.varray_2d.copy()
                varray_2d[0, 3, 4] = bad_value
                vfield_2d = _make_vfield(varray_2d=varray_2d)
                with self.assertRaisesRegex(ValueError, "<vfield_2d>"):
                    compute_lic.compute_lic_sfield(vfield_2d)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
