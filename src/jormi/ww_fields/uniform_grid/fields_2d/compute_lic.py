## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_arrays, validate_types
from vegtamr import lic

## local
from jormi.ww_fields.uniform_grid.fields_2d import (
    compute_spectra,
    domain_models,
    field_models,
)

##
## === CONSTANTS
##

## `vegtamr` refuses anything shorter
_MIN_STREAMLENGTH: int = 5

##
## === INTERNAL HELPERS
##


def _ensure_field_has_lines(
    varray_2d: NDArray[Any],
) -> None:
    validate_arrays.ensure_finite_array(
        array=varray_2d,
        param_name="<vfield_2d>",
    )
    has_lines = numpy.any(varray_2d != 0.0)
    if not has_lines:
        raise ValueError(
            "`<vfield_2d>` is zero everywhere, so it has no lines to draw;"
            " a slice of a 3D field can be zero in its plane while its out-of-plane component is not.",
        )


def _convert_to_cell_units(
    *,
    varray_2d: NDArray[Any],
    uniform_grid_domain_2d: domain_models.UniformGridDomain_2D,
) -> NDArray[Any]:
    """
    Divide each component by the cell width along its axis, relative to the smaller of the two.

    `vegtamr` steps from cell to cell as if cells were square, so without this the lines are
    tilted where they are not.
    """
    cell_widths = numpy.array(uniform_grid_domain_2d.cell_widths)
    relative_cell_widths = cell_widths / numpy.min(cell_widths)
    return varray_2d / relative_cell_widths[:, numpy.newaxis, numpy.newaxis]


def _compute_streamlength(
    *,
    vfield_2d: field_models.VectorField_2D,
    stroke_multiple: float,
) -> int:
    """
    Return the stroke length in cells, which `vegtamr` calls `streamlength`: `stroke_multiple` correlation lengths, but
    never more than the shortest side of the domain. A uniform field also uses that side: its lines are straight, so any
    length follows them.
    """
    max_streamlength = min(vfield_2d.domain.resolution)
    varray_2d = field_models.extract_2d_varray(vfield_2d)
    component_ranges = numpy.ptp(varray_2d, axis=(1, 2))
    is_uniform = numpy.all(component_ranges == 0.0)
    if is_uniform:
        return max_streamlength
    else:
        correlation_length = compute_spectra.compute_correlation_length(vfield_2d)
        stroke_length = stroke_multiple * correlation_length
        typical_cell_width = numpy.sqrt(vfield_2d.domain.cell_area)
        streamlength = round(stroke_length / typical_cell_width)
        if streamlength < _MIN_STREAMLENGTH:
            num_cells_per_correlation_length = correlation_length / typical_cell_width
            raise ValueError(
                f"`<stroke_multiple>` must give strokes of at least {_MIN_STREAMLENGTH} cells to show a direction;"
                f" got {stroke_multiple}, which gives {streamlength}. The correlation length of `<vfield_2d>` is"
                f" {num_cells_per_correlation_length:.1f} cells; use a larger multiple.",
            )
        return min(streamlength, max_streamlength)


##
## === LINE INTEGRAL CONVOLUTION
##


def compute_lic_sfield(
    vfield_2d: field_models.VectorField_2D,
    *,
    stroke_multiple: float = 1.0,
) -> field_models.ScalarField_2D:
    """
    Compute the line integral convolution (LIC) of a 2D vector field: a texture smeared along its field lines.

    The values lie between 0 and 1, and only their pattern has a meaning. Lines wrap around the
    domain only if both axes are periodic. For any other setting, call `vegtamr` directly.

    Parameters
    ---
    - `stroke_multiple`:
        Positive; the length of the strokes that the texture is smeared into, as a multiple of the
        correlation length of the field. That stroke length is what `vegtamr` calls `streamlength`,
        and is never more than the shortest side of the domain. Larger values draw longer and broader strokes.
    """
    validate_types.ensure_finite_scalar(
        param=stroke_multiple,
        param_name="<stroke_multiple>",
        require_positive=True,
        allow_zero=False,
    )
    varray_2d = field_models.extract_2d_varray(
        vfield_2d=vfield_2d,
        param_name="<vfield_2d>",
    )
    _ensure_field_has_lines(varray_2d)
    streamlength = _compute_streamlength(
        vfield_2d=vfield_2d,
        stroke_multiple=stroke_multiple,
    )
    varray_2d_in_cells = _convert_to_cell_units(
        varray_2d=varray_2d,
        uniform_grid_domain_2d=vfield_2d.domain,
    )
    lic_sarray_2d = lic.compute_lic_with_postprocessing(
        vfield=varray_2d_in_cells,
        streamlength=streamlength,
        filter_sigma=float(streamlength),
        use_periodic_BCs=all(vfield_2d.domain.periodicity),
        data_format="xy",
        verbose=False,
    )
    return field_models.ScalarField_2D.from_2d_sarray(
        sarray_2d=lic_sarray_2d,
        uniform_grid_domain_2d=vfield_2d.domain,
        field_name=f"{vfield_2d.field_name}_lic",
        latex_label=rf"\mathrm{{LIC}}({vfield_2d.latex_label})",
        sim_time=vfield_2d.sim_time,
    )


## } MODULE
