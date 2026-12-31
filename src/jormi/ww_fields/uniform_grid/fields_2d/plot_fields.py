## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

from matplotlib.contour import QuadContourSet as mpl_QuadContourSet
from matplotlib.streamplot import StreamplotSet as mpl_StreamplotSet
from numpy.typing import NDArray

## personal
from heimdall import bounds_types
from saga import (
    add_color,
    box_positions,
    color_palettes,
    latex_labels,
    manage_figure,
    plot_data,
)

## local
from jormi.ww_fields import _field_models, cartesian_axes
from jormi.ww_fields.uniform_grid.fields_2d import domain_models, field_models

##
## === INTERNAL HELPERS
##


def _create_array_axes(
    uniform_grid_domain_2d: domain_models.UniformGridDomain_2D,
) -> plot_data.ArrayAxes:
    x0_bounds, x1_bounds = uniform_grid_domain_2d.domain_bounds
    return plot_data.ArrayAxes(
        data_format="xy",
        axis0_bounds=x0_bounds,
        axis1_bounds=x1_bounds,
    )


def _get_in_plane_axes(
    uniform_grid_domain_2d: domain_models.UniformGridDomain_2D,
) -> tuple[cartesian_axes.CartesianAxis_3D, cartesian_axes.CartesianAxis_3D]:
    """Return the axes that the domain lies along; those left after slicing, if it was sliced from 3D."""
    if isinstance(uniform_grid_domain_2d, domain_models.UniformGridDomain_2D_Sliced3D):
        out_of_plane_axis = uniform_grid_domain_2d.out_of_plane_axis
    else:
        out_of_plane_axis = cartesian_axes.CartesianAxis_3D.X2
    x0_axis, x1_axis = [
        _axis for _axis in cartesian_axes.DEFAULT_3D_AXES_ORDER if _axis is not out_of_plane_axis
    ]
    return x0_axis, x1_axis


##
## === LABEL AXES
##


def add_axis_labels(
    *,
    panel: manage_figure.Panel,
    uniform_grid_domain_2d: domain_models.UniformGridDomain_2D,
) -> None:
    """Label the axes of `panel` by the axes that the domain lies along, e.g. `x_1` and `x_2` for a slice across `x_0`."""
    domain_models.ensure_2d_uniform_grid_domain(uniform_grid_domain_2d)
    x0_axis, x1_axis = _get_in_plane_axes(uniform_grid_domain_2d)
    panel.set_xlabel(x0_axis.axis_latex_label.label)
    panel.set_ylabel(x1_axis.axis_latex_label.label)


##
## === PLOT SCALAR FIELDS
##


def plot_2d_sfield(
    sfield_2d: field_models.ScalarField_2D,
    *,
    panel: manage_figure.Panel,
    palette_config: add_color.PaletteConfig | None = None,
    colorbar_bounds: bounds_types.IncreasingBounds | None = None,
    texture_sfield_2d: field_models.ScalarField_2D | None = None,
    texture_strength: float = plot_data.DEFAULT_TEXTURE_STRENGTH,
    add_colorbar: bool = True,
    colorbar_side: box_positions.Positions.PositionLike = box_positions.Positions.Side.Right,
    label_axes: bool = True,
) -> color_palettes.ColorPalette:
    """
    Draw a 2D scalar field over its own domain, with its label on the colorbar; return the palette it was drawn through.

    Values are drawn as they are. To plot the logarithm of a field, pass a field that holds the
    logarithm, so that its label says so too.

    Parameters
    ---
    - `texture_sfield_2d`:
        Field on the same domain to darken the image by, with values between 0 and 1; made for
        the output of `compute_lic.compute_lic_sfield`.

    - `label_axes`:
        `False` leaves the axis labels to the caller, e.g. to add units, or for panels that share an axis.
    """
    sarray_2d = field_models.extract_2d_sarray(
        sfield_2d=sfield_2d,
        param_name="<sfield_2d>",
    )
    if texture_sfield_2d is None:
        texture_sarray_2d = None
    else:
        texture_sarray_2d = field_models.extract_2d_sarray(
            sfield_2d=texture_sfield_2d,
            param_name="<texture_sfield_2d>",
        )
        _field_models.ensure_domain_matches_field(
            field=texture_sfield_2d,
            domain=sfield_2d.domain,
            domain_name="<sfield_2d>.domain",
            field_name="<texture_sfield_2d>",
        )
    colorbar_label = latex_labels.LatexLabel(content=sfield_2d.latex_label)
    palette = plot_data.plot_2d_array(
        panel=panel,
        array_2d=sarray_2d,
        array_axes=_create_array_axes(sfield_2d.domain),
        palette_config=palette_config,
        colorbar_bounds=colorbar_bounds,
        texture_array_2d=texture_sarray_2d,
        texture_strength=texture_strength,
        add_colorbar=add_colorbar,
        colorbar_label=colorbar_label.label,
        colorbar_side=colorbar_side,
    )
    if label_axes:
        add_axis_labels(
            panel=panel,
            uniform_grid_domain_2d=sfield_2d.domain,
        )
    return palette


def plot_2d_sfield_contours(
    sfield_2d: field_models.ScalarField_2D,
    *,
    panel: manage_figure.Panel,
    levels: int | NDArray[numpy.floating] = 10,
    color: str = "white",
    line_width_pt: float | None = None,
) -> mpl_QuadContourSet:
    """Draw contours of a 2D scalar field over its own domain; `line_width_pt` defaults to the width the active style draws data at."""
    sarray_2d = field_models.extract_2d_sarray(
        sfield_2d=sfield_2d,
        param_name="<sfield_2d>",
    )
    return plot_data.plot_2d_contours(
        panel=panel,
        array_2d=sarray_2d,
        array_axes=_create_array_axes(sfield_2d.domain),
        levels=levels,
        color=color,
        linewidth_pt=line_width_pt,
    )


##
## === PLOT VECTOR FIELDS
##


def plot_2d_vfield_streamlines(
    vfield_2d: field_models.VectorField_2D,
    *,
    panel: manage_figure.Panel,
    color: str = "white",
    line_width_pt: float | None = None,
    streamline_density: float = 2.0,
) -> mpl_StreamplotSet:
    """Draw streamlines of a 2D vector field over its own domain; `line_width_pt` defaults to the width the active style draws data at."""
    varray_2d = field_models.extract_2d_varray(
        vfield_2d=vfield_2d,
        param_name="<vfield_2d>",
    )
    ## the component along x_0 runs along the columns of the plot
    comp_0_sarray_2d, comp_1_sarray_2d = varray_2d
    return plot_data.plot_2d_streamlines(
        panel=panel,
        array_2d_rows=comp_1_sarray_2d,
        array_2d_cols=comp_0_sarray_2d,
        array_axes=_create_array_axes(vfield_2d.domain),
        streamline_width_pt=line_width_pt,
        streamline_density=streamline_density,
        color=color,
    )


## } MODULE
