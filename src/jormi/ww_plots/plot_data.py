## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import typing

from dataclasses import dataclass

## third-party
import numpy

from matplotlib import patches as mpl_patches
from numpy import typing as numpy_typing

## personal
from heimdall import (
    bounds_types,
    validate_arrays,
    validate_types,
)

## local
from jormi.ww_arrays import estimate_distributions
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    color_palettes,
    manage_figure,
    style_figure,
)
from jormi.ww_types import array_types, box_positions

##
## === DATA TYPES
##

DataFormat = typing.Literal["xy", "ij"]


@dataclass(frozen=True)
class ArrayAxes:
    """
    How a 2D array sits in a plot: its indexing, and the physical bounds of each array axis.

    Fields
    ---
    - `data_format`:
        `"xy"` when the array is indexed [x, y]; `"ij"` when it is indexed [rows, cols],
        where rows run along y and cols along x.

    - `axis0_bounds`:
        Physical bounds spanned by the first array axis: the outer edges of its first and last
        cells, so each value sits at the centre of its cell.

    - `axis1_bounds`:
        Physical bounds spanned by the second array axis, as for `axis0_bounds`.
    """

    data_format: DataFormat
    axis0_bounds: bounds_types.StrictlyIncreasingBounds
    axis1_bounds: bounds_types.StrictlyIncreasingBounds

    def __post_init__(
        self,
    ) -> None:
        if self.data_format not in typing.get_args(DataFormat):
            raise ValueError(f"`data_format` must be 'xy' or 'ij'; got `{self.data_format}`.")
        validate_types.ensure_type(
            param=self.axis0_bounds,
            valid_types=bounds_types.StrictlyIncreasingBounds,
            param_name="axis0_bounds",
        )
        validate_types.ensure_type(
            param=self.axis1_bounds,
            valid_types=bounds_types.StrictlyIncreasingBounds,
            param_name="axis1_bounds",
        )

    @property
    def x_bounds(
        self,
    ) -> bounds_types.StrictlyIncreasingBounds:
        if self.data_format == "xy":
            return self.axis0_bounds
        else:
            return self.axis1_bounds

    @property
    def y_bounds(
        self,
    ) -> bounds_types.StrictlyIncreasingBounds:
        if self.data_format == "xy":
            return self.axis1_bounds
        else:
            return self.axis0_bounds


@dataclass(frozen=True)
class RGBImage:
    """
    Image held as its red, green and blue channels.

    Fields
    ---
    - `red`, `green`, `blue`:
        2D arrays of one shape; finite, with values between 0 and 1.
    """

    red: array_types.Array2D
    green: array_types.Array2D
    blue: array_types.Array2D

    def __post_init__(
        self,
    ) -> None:
        for channel_name, channel_array in self._named_channels():
            validate_arrays.ensure_dims(
                array=channel_array,
                num_dims=2,
                param_name=channel_name,
            )
            validate_arrays.ensure_finite_array(
                array=channel_array,
                param_name=channel_name,
            )
            validate_arrays.ensure_in_bounds_array(
                array=channel_array,
                min_value=0.0,
                max_value=1.0,
                param_name=channel_name,
            )
        validate_arrays.ensure_same_shape(
            array_a=self.red,
            array_b=self.green,
            param_name_a="red",
            param_name_b="green",
        )
        validate_arrays.ensure_same_shape(
            array_a=self.red,
            array_b=self.blue,
            param_name_a="red",
            param_name_b="blue",
        )

    def _named_channels(
        self,
    ) -> tuple[tuple[str, array_types.Array2D], ...]:
        return (
            ("red", self.red),
            ("green", self.green),
            ("blue", self.blue),
        )

    @property
    def shape(
        self,
    ) -> tuple[int, int]:
        return self.red.shape

    def stack_channels_last(
        self,
    ) -> numpy_typing.NDArray[numpy.floating[typing.Any]]:
        """Return the image as one array of shape (*shape, 3), channels in red, green, blue order."""
        return numpy.stack(
            [self.red, self.green, self.blue],
            axis=-1,
        )


##
## === INTERNAL HELPERS
##


def as_plot_view(
    *,
    data_array: numpy_typing.NDArray[typing.Any],
    array_axes: ArrayAxes,
) -> numpy_typing.NDArray[typing.Any]:
    """Convert an array to the [rows, cols, ...] layout matplotlib draws, swapping the first two axes of an array indexed [x, y]."""
    validate_types.ensure_type(
        param=array_axes,
        valid_types=ArrayAxes,
        param_name="array_axes",
    )
    if array_axes.data_format == "xy":
        return numpy.swapaxes(data_array, 0, 1)
    else:
        return data_array


def _apply_axis_limits(
    *,
    panel: manage_figure.Panel,
    array_axes: ArrayAxes,
) -> None:
    panel.set_xlim(
        (
            array_axes.x_bounds.lower,
            array_axes.x_bounds.upper,
        ),
    )
    panel.set_ylim(
        (
            array_axes.y_bounds.lower,
            array_axes.y_bounds.upper,
        ),
    )


def _compute_colorbar_value_bounds(
    *,
    array_2d: numpy_typing.NDArray[typing.Any],
    colorbar_bounds: bounds_types.IncreasingBounds | None,
) -> bounds_types.IncreasingBounds:
    """
    Calculate the value bounds for colorbar scaling.

    If `colorbar_bounds` is provided, validate and use it directly. Otherwise, infer from the finite
    values in `array_2d`, with a small pad applied.
    """
    finite_mask = numpy.isfinite(array_2d)
    ## validate user supplied bounds and return directly
    if colorbar_bounds is not None:
        validate_types.ensure_type(
            param=colorbar_bounds,
            valid_types=bounds_types.IncreasingBounds,
            param_name="colorbar_bounds",
        )
        in_bounds_mask = finite_mask & (array_2d >= colorbar_bounds.lower) & (array_2d <= colorbar_bounds.upper)
        if not numpy.any(in_bounds_mask):
            raise ValueError(f"`colorbar_bounds` does not overlap with data; got `{colorbar_bounds}`.")
        return colorbar_bounds
    else:
        ## infer bounds from data, with a small pad to avoid degenerate colormaps
        if not numpy.any(finite_mask):
            raise ValueError("array contains no finite values; cannot infer colorbar bounds.")
        min_value = float(
            numpy.min(
                array_2d[finite_mask],
            ),
        )
        max_value = float(
            numpy.max(
                array_2d[finite_mask],
            ),
        )
        if min_value == max_value:
            if min_value == 0.0:
                pad_value = 1e-12
            else:
                pad_value = 1e-12 * abs(min_value)
            min_value -= pad_value
            max_value += pad_value
        ## widen each bound by 1% of its magnitude, so the extremes stay inside the bounds for either sign
        return bounds_types.IncreasingBounds(
            lower=min_value - 0.01 * abs(min_value),
            upper=max_value + 0.01 * abs(max_value),
        )


##
## === PLOT FUNCTIONS
##


def plot_2d_array(
    *,
    panel: manage_figure.Panel,
    array_2d: numpy_typing.NDArray[typing.Any],
    array_axes: ArrayAxes,
    data_aspect_ratio: typing.Literal["equal", "auto"] = "equal",
    colorbar_bounds: bounds_types.IncreasingBounds | None = None,
    palette_config: add_color.PaletteConfig | None = None,
    alpha: float = 1.0,
    add_colorbar: bool = True,
    colorbar_label: str | None = None,
    colorbar_side: box_positions.Positions.PositionLike = box_positions.Positions.Side.Right,
    figure_params: style_figure.FigureParams | None = None,
) -> color_palettes.ColorPalette:
    """
    Draw `array_2d` onto `panel`, with a colorbar beside it unless one is turned down.

    Returns the palette it was drawn through, so a caller can key a colorbar of their own
    to it: a shared one across panels, or one placed where this function would not put it.
    """
    if palette_config is None:
        palette_config = add_color.SequentialPaletteConfig()
    validate_arrays.ensure_dims(
        array=array_2d,
        num_dims=2,
    )
    array_view = as_plot_view(
        data_array=array_2d,
        array_axes=array_axes,
    )
    ## a discrete palette is bounded by its own bin edges, so there are no bounds to take
    ## from the data, and none to accept from the caller either
    if isinstance(palette_config, add_color.DiscretePaletteConfig):
        if colorbar_bounds is not None:
            raise ValueError(
                "`colorbar_bounds` cannot apply to a discrete palette; its `bin_edges`"
                " already bound it.",
            )
        palette = add_color.make_palette(config=palette_config)
    else:
        value_bounds = _compute_colorbar_value_bounds(
            array_2d=array_view,
            colorbar_bounds=colorbar_bounds,
        )
        palette = add_color.make_palette(
            config=palette_config,
            value_bounds=value_bounds,
        )
    panel.imshow(
        array_view,
        extent=(
            array_axes.x_bounds.lower,
            array_axes.x_bounds.upper,
            array_axes.y_bounds.lower,
            array_axes.y_bounds.upper,
        ),
        aspect=data_aspect_ratio,
        origin="lower",
        cmap=palette.mpl_cmap,
        norm=palette.mpl_norm,
        alpha=alpha,
    )
    _apply_axis_limits(
        panel=panel,
        array_axes=array_axes,
    )
    if add_colorbar:
        add_color.add_colorbar(
            panels=panel,
            palette=palette,
            label=colorbar_label,
            colorbar_side=colorbar_side,
            figure_params=figure_params,
        )
    return palette


def plot_2d_rgb_image(
    *,
    panel: manage_figure.Panel,
    rgb_image: RGBImage,
    array_axes: ArrayAxes,
    data_aspect_ratio: typing.Literal["equal", "auto"] = "equal",
) -> None:
    """Draw `rgb_image` onto `panel`, its channels placed by `array_axes` as `plot_2d_array` places an array."""
    validate_types.ensure_type(
        param=rgb_image,
        valid_types=RGBImage,
        param_name="rgb_image",
    )
    rgb_view = as_plot_view(
        data_array=rgb_image.stack_channels_last(),
        array_axes=array_axes,
    )
    panel.imshow(
        rgb_view,
        extent=(
            array_axes.x_bounds.lower,
            array_axes.x_bounds.upper,
            array_axes.y_bounds.lower,
            array_axes.y_bounds.upper,
        ),
        aspect=data_aspect_ratio,
        origin="lower",
    )
    _apply_axis_limits(
        panel=panel,
        array_axes=array_axes,
    )


def _compute_cell_centers(
    *,
    axis_bounds: bounds_types.StrictlyIncreasingBounds,
    num_cells: int,
) -> numpy_typing.NDArray[typing.Any]:
    """Centres of `num_cells` equal cells filling `axis_bounds`, where `plot_2d_array` draws each value."""
    cell_width = (axis_bounds.upper - axis_bounds.lower) / num_cells
    cell_indices = numpy.arange(num_cells, dtype=numpy.float64)
    return axis_bounds.lower + (cell_indices + 0.5) * cell_width


def _generate_grid(
    *,
    field_shape: tuple[int, int],
    array_axes: ArrayAxes,
) -> tuple[numpy_typing.NDArray[typing.Any], numpy_typing.NDArray[typing.Any]]:
    """Cell-centre coordinates of a plot view, so an overlay lines up with the image `plot_2d_array` draws."""
    num_rows, num_cols = field_shape
    coords_x = _compute_cell_centers(
        axis_bounds=array_axes.x_bounds,
        num_cells=num_cols,
    )
    coords_y = _compute_cell_centers(
        axis_bounds=array_axes.y_bounds,
        num_cells=num_rows,
    )
    grid_x, grid_y = numpy.meshgrid(
        coords_x,
        coords_y,
        indexing="xy",
    )
    return grid_x, grid_y


def plot_2d_quiver(
    *,
    panel: manage_figure.Panel,
    array_2d_rows: numpy_typing.NDArray[typing.Any],
    array_2d_cols: numpy_typing.NDArray[typing.Any],
    array_axes: ArrayAxes,
    num_quivers: int = 25,
    quiver_width_fraction: float = 5e-3,
    color: str = "white",
):
    validate_arrays.ensure_dims(
        array=array_2d_rows,
        num_dims=2,
    )
    validate_arrays.ensure_dims(
        array=array_2d_cols,
        num_dims=2,
    )
    validate_arrays.ensure_same_shape(
        array_a=array_2d_rows,
        array_b=array_2d_cols,
        param_name_a="array_2d_rows",
        param_name_b="array_2d_cols",
    )
    array_2d_rows = as_plot_view(
        data_array=array_2d_rows,
        array_axes=array_axes,
    )
    array_2d_cols = as_plot_view(
        data_array=array_2d_cols,
        array_axes=array_axes,
    )
    grid_x, grid_y = _generate_grid(
        field_shape=typing.cast(tuple[int, int], array_2d_rows.shape),
        array_axes=array_axes,
    )
    quiver_step_rows = max(1, array_2d_rows.shape[0] // num_quivers)
    quiver_step_cols = max(1, array_2d_cols.shape[1] // num_quivers)
    quiver_obj = panel.quiver(
        grid_x[::quiver_step_rows, ::quiver_step_cols],
        grid_y[::quiver_step_rows, ::quiver_step_cols],
        array_2d_cols[::quiver_step_rows, ::quiver_step_cols],
        array_2d_rows[::quiver_step_rows, ::quiver_step_cols],
        width=quiver_width_fraction,
        color=color,
    )
    _apply_axis_limits(
        panel=panel,
        array_axes=array_axes,
    )
    return quiver_obj


def plot_2d_streamlines(
    *,
    panel: manage_figure.Panel,
    array_2d_rows: numpy_typing.NDArray[typing.Any],
    array_2d_cols: numpy_typing.NDArray[typing.Any],
    array_axes: ArrayAxes,
    streamline_width_pt: float | None = None,
    streamline_density: float = 2.0,
    arrow_size: float = 0.5,
    color: str = "white",
    broken_streamlines: bool = True,
    figure_params: style_figure.FigureParams | None = None,
):
    """`streamline_width_pt` defaults to the width the active style draws data at."""
    if streamline_width_pt is None:
        if figure_params is None:
            figure_params = style_figure.get_figure_params()
        streamline_width_pt = figure_params.artist_params.line_width_pt
    validate_arrays.ensure_dims(
        array=array_2d_rows,
        num_dims=2,
    )
    validate_arrays.ensure_dims(
        array=array_2d_cols,
        num_dims=2,
    )
    validate_arrays.ensure_same_shape(
        array_a=array_2d_rows,
        array_b=array_2d_cols,
        param_name_a="array_2d_rows",
        param_name_b="array_2d_cols",
    )
    array_2d_rows = as_plot_view(
        data_array=array_2d_rows,
        array_axes=array_axes,
    )
    array_2d_cols = as_plot_view(
        data_array=array_2d_cols,
        array_axes=array_axes,
    )
    grid_x, grid_y = _generate_grid(
        field_shape=typing.cast(tuple[int, int], array_2d_rows.shape),
        array_axes=array_axes,
    )
    stream_obj = panel.streamplot(
        grid_x,
        grid_y,
        array_2d_cols,
        array_2d_rows,
        linewidth=streamline_width_pt,
        density=streamline_density,
        arrowsize=arrow_size,
        color=color,
        broken_streamlines=broken_streamlines,
    )
    _apply_axis_limits(
        panel=panel,
        array_axes=array_axes,
    )
    return stream_obj


def plot_2d_contours(
    *,
    panel: manage_figure.Panel,
    array_2d: numpy_typing.NDArray[typing.Any],
    array_axes: ArrayAxes,
    levels: int | numpy_typing.NDArray[typing.Any] = 10,
    color: str = "white",
    linewidth_pt: float | None = None,
    linestyle: str = "-",
    figure_params: style_figure.FigureParams | None = None,
):
    """`linewidth_pt` defaults to the width the active style draws data at."""
    if linewidth_pt is None:
        if figure_params is None:
            figure_params = style_figure.get_figure_params()
        linewidth_pt = figure_params.artist_params.line_width_pt
    validate_arrays.ensure_dims(
        array=array_2d,
        num_dims=2,
    )
    array_view = as_plot_view(
        data_array=array_2d,
        array_axes=array_axes,
    )
    grid_x, grid_y = _generate_grid(
        field_shape=typing.cast(tuple[int, int], array_view.shape),
        array_axes=array_axes,
    )
    contour_obj = panel.contour(
        grid_x,
        grid_y,
        array_view,
        levels=levels,
        colors=color,
        linewidths=linewidth_pt,
        linestyles=linestyle,
    )
    _apply_axis_limits(
        panel=panel,
        array_axes=array_axes,
    )
    return contour_obj


##
## === 1D DATA
##


def plot_pdf(
    *,
    panel: manage_figure.Panel,
    estimated_pdf: estimate_distributions.EstimatedPDF,
    color: annotate_panel.ColorType | None = None,
    linewidth_pt: float | None = None,
    linestyle: str = "-",
    label: str | None = None,
    figure_params: style_figure.FigureParams | None = None,
) -> mpl_patches.StepPatch:
    """
    Draw the log10 density of `estimated_pdf` as one flat step across each bin, so the binning stays visible.

    Each step spans its bin edges, centred on its bin centre. An empty bin leaves a gap, and the
    curve never closes down to a baseline. `linewidth_pt` defaults to the width the active style
    draws data at.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    if linewidth_pt is None:
        linewidth_pt = figure_params.artist_params.line_width_pt
    validate_types.ensure_type(
        param=estimated_pdf,
        valid_types=estimate_distributions.EstimatedPDF,
        param_name="estimated_pdf",
    )
    step_patch = panel.stairs(
        estimated_pdf.log10_densities,
        estimated_pdf.bin_edges,
        baseline=None,
        color=color,
        linewidth=linewidth_pt,
        linestyle=linestyle,
        label=label,
    )
    return step_patch


## } MODULE
