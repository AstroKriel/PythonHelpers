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
from saga import latex_labels

## local
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models

##
## === HELPERS
##

_RESOLUTION = (4, 4, 4)
_UNIT_BOUNDS = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)


def _make_3d_uniform_grid_domain() -> domain_models.UniformGridDomain_3D:
    return domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=_RESOLUTION,
        domain_bounds=(_UNIT_BOUNDS, _UNIT_BOUNDS, _UNIT_BOUNDS),
    )


def _make_sfield_3d() -> field_models.ScalarField_3D:
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=numpy.ones(_RESOLUTION),
        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
        field_name="density",
        latex_label=r"\rho",
    )


def _make_vfield_3d() -> field_models.VectorField_3D:
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=numpy.ones((3, ) + _RESOLUTION),
        uniform_grid_domain_3d=_make_3d_uniform_grid_domain(),
        field_name="velocity",
        latex_label=r"\vec{v}",
    )


##
## === TEST SUITES
##


class TestGetSfieldLatexLabel(unittest.TestCase):

    def test_returns_latex_label(
        self,
    ):
        latex_label = field_models.get_sfield_latex_label(sfield_3d=_make_sfield_3d())
        self.assertIsInstance(latex_label, latex_labels.LatexLabel)

    def test_content_matches_sfield_latex_label(
        self,
    ):
        sfield_3d = _make_sfield_3d()
        latex_label = field_models.get_sfield_latex_label(sfield_3d=sfield_3d)
        self.assertEqual(latex_label.content, sfield_3d.latex_label)

    def test_get_sfield_latex_label_wraps_content_in_dollars(
        self,
    ):
        latex_label = field_models.get_sfield_latex_label(sfield_3d=_make_sfield_3d())
        self.assertEqual(latex_label.label, r"$\rho$")

    def test_rejects_vfield(
        self,
    ):
        with self.assertRaises(TypeError):
            field_models.get_sfield_latex_label(
                sfield_3d=_make_vfield_3d(),  # pyright: ignore[reportArgumentType]
            )


class TestGetVcompLatexLabel(unittest.TestCase):

    def test_returns_latex_label(
        self,
    ):
        latex_label = field_models.get_vcomp_latex_label(
            vfield_3d=_make_vfield_3d(),
            comp_axis=cartesian_axes.CartesianAxis_3D.X0,
        )
        self.assertIsInstance(latex_label, latex_labels.LatexLabel)

    def test_get_vcomp_latex_label_uses_bracket_subscript_notation(
        self,
    ):
        latex_label = field_models.get_vcomp_latex_label(
            vfield_3d=_make_vfield_3d(),
            comp_axis=cartesian_axes.CartesianAxis_3D.X0,
        )
        self.assertEqual(latex_label.label, r"$\left[\vec{v}\right]_0$")


## } U-TEST
