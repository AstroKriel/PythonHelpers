## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

from typing import Any

## third-party
import numpy

## personal
from heimdall import bounds_types

## local
from jormi.ww_arrays.uniform_grid.farrays_2d import compute_spectra as compute_farray_spectra
from jormi.ww_fields.uniform_grid.fields_2d import (
    compute_spectra as compute_field_spectra,
    domain_models,
    field_models,
)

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
    resolution: tuple[int, int],
) -> domain_models.UniformGridDomain_2D:
    return domain_models.UniformGridDomain_2D(
        periodicity=(True, True),
        resolution=resolution,
        domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS),
    )


def _make_sfield(
    sarray_2d: numpy.ndarray[Any, numpy.dtype[Any]],
) -> field_models.ScalarField_2D:
    return field_models.ScalarField_2D.from_2d_sarray(
        sarray_2d=sarray_2d,
        uniform_grid_domain_2d=_make_2d_uniform_grid_domain(sarray_2d.shape),
        field_name="q",
        latex_label="q",
    )


def _make_vfield(
    varray_2d: numpy.ndarray[Any, numpy.dtype[Any]],
) -> field_models.VectorField_2D:
    return field_models.VectorField_2D.from_2d_varray(
        varray_2d=varray_2d,
        uniform_grid_domain_2d=_make_2d_uniform_grid_domain(varray_2d.shape[1:]),
        field_name="v",
        latex_label="v",
    )


##
## === TEST SUITES
##


class TestFieldMatchesArrayLevelKernel(unittest.TestCase):
    """Confirm the field-level path (extracting fdata.farray + domain.resolution)
    matches the array-level kernel exactly, for both scalar and vector fields."""

    def test_sfield_matches_array_level_kernel(
        self,
    ) -> None:
        num_cells = 8
        resolution_2d = (num_cells, num_cells)
        random_generator = numpy.random.default_rng(0)
        sarray_2d = random_generator.standard_normal(resolution_2d)
        sfield = _make_sfield(sarray_2d)
        field_level_spectrum = compute_field_spectra.compute_isotropic_power_spectrum_field(sfield)
        array_level_spectrum = compute_farray_spectra.compute_isotropic_power_spectrum_sarray(
            sarray_2d=sarray_2d,
            resolution_2d=resolution_2d,
        )
        numpy.testing.assert_allclose(
            field_level_spectrum.power_spectrum_1d,
            array_level_spectrum.power_spectrum_1d,
        )

    def test_vfield_matches_array_level_kernel(
        self,
    ) -> None:
        num_cells = 8
        resolution_2d = (num_cells, num_cells)
        random_generator = numpy.random.default_rng(1)
        varray_2d = random_generator.standard_normal((2, *resolution_2d))
        vfield = _make_vfield(varray_2d)
        field_level_spectrum = compute_field_spectra.compute_isotropic_power_spectrum_field(vfield)
        array_level_spectrum = compute_farray_spectra.compute_isotropic_power_spectrum_varray(
            varray_2d=varray_2d,
            resolution_2d=resolution_2d,
        )
        numpy.testing.assert_allclose(
            field_level_spectrum.power_spectrum_1d,
            array_level_spectrum.power_spectrum_1d,
        )


class TestFieldTypeValidation(unittest.TestCase):
    """compute_isotropic_power_spectrum_field must reject anything that isn't a
    supported 2D field type, rather than silently misinterpreting it."""

    def test_accepts_sfield(
        self,
    ) -> None:
        sfield = _make_sfield(numpy.ones((8, 8)))
        compute_field_spectra.compute_isotropic_power_spectrum_field(sfield)

    def test_accepts_vfield(
        self,
    ) -> None:
        vfield = _make_vfield(numpy.ones((2, 8, 8)))
        compute_field_spectra.compute_isotropic_power_spectrum_field(vfield)

    def test_rejects_bare_array(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            compute_field_spectra.compute_isotropic_power_spectrum_field(
                numpy.ones((8, 8)),  # pyright: ignore[reportArgumentType]
            )

    def test_rejects_none(
        self,
    ) -> None:
        with self.assertRaises(TypeError):
            compute_field_spectra.compute_isotropic_power_spectrum_field(
                None,  # pyright: ignore[reportArgumentType]
            )


class TestCorrelationLengthField(unittest.TestCase):

    def test_scalar_and_vector_fields_give_the_wavelength_in_domain_units(
        self,
    ) -> None:
        x0_phase = 2.0 * numpy.pi * 4 * numpy.arange(32) / 32
        wave = numpy.broadcast_to(
            numpy.cos(x0_phase)[:, numpy.newaxis],
            (32, 32),
        )
        sfield_2d = _make_sfield(wave)
        vfield_2d = _make_vfield(numpy.stack([wave, wave]))
        for field_2d in (sfield_2d, vfield_2d):
            with self.subTest(field_type=type(field_2d).__name__):
                correlation_length = compute_field_spectra.compute_correlation_length(field_2d)
                self.assertAlmostEqual(correlation_length, 0.25)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
