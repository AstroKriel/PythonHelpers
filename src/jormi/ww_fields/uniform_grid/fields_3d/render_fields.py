## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass
from typing import TypeAlias, cast

## third-party
import numpy

## personal
from heimdall import (
    bounds_types,
    validate_arrays,
    validate_types,
)
from hlidskjalf import backdrop, scene_types
from hlidskjalf.scenes.volumes import volume_scene, wireframe
from hlidskjalf.views import render_pictures
from saga import (
    add_color,
    box_positions,
    color_palettes,
    latex_labels,
    manage_figure,
    plot_data,
)

## local
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models

##
## === TYPE ALIASES
##

RGBColor: TypeAlias = tuple[float, float, float]

##
## === GLOBAL PARAMS
##

NUM_TABLE_ENTRIES: int = 256
WHITE: RGBColor = (1.0, 1.0, 1.0)
BLACK: RGBColor = (0.0, 0.0, 0.0)
## relative to the diagonal of the domain, so that every domain looks alike in any unit of length
DEFAULT_LINE_WIDTH_FRACTION: float = 0.003
CAMERA_DISTANCE_FRACTION: float = 2.5
## where the camera looks from, in radians
DEFAULT_AZIMUTH: float = 0.6
DEFAULT_ELEVATION: float = 0.4
## the default palette of `saga` reversed, so that high values are dark and stand out from the white background
DEFAULT_PALETTE_NAME: str = "cmr.arctic_r"
## of the height or width of the panel; the domain does not reach the edges of the picture, so neither does the bar
COLORBAR_LENGTH_FRACTION: float = 0.8

##
## === DATA TYPES
##


@dataclass(frozen=True)
class OpacityRamp:
    """
    How opaque each value is: clear at the lower bound of the palette, and rising to the upper bound as a power law.

    Fields
    ---
    - `max_optical_depth`:
        Positive; the optical depth across the shortest side of a domain filled with the upper bound.

    - `exponent`:
        Positive; a larger one hides more of the low values, so that the high ones behind them can be seen.
    """

    max_optical_depth: float = 25.0
    exponent: float = 3.0

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_float(
            param=self.max_optical_depth,
            param_name="<max_optical_depth>",
            allow_none=False,
            allow_zero=False,
            require_positive=True,
        )
        validate_types.ensure_finite_float(
            param=self.exponent,
            param_name="<exponent>",
            allow_none=False,
            allow_zero=False,
            require_positive=True,
        )


DEFAULT_OPACITY_RAMP: OpacityRamp = OpacityRamp()

##
## === INTERNAL HELPERS
##


def _create_box(
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
) -> scene_types.Box:
    x0_bounds, x1_bounds, x2_bounds = uniform_grid_domain_3d.domain_bounds
    return scene_types.Box(
        lower_corner=(x0_bounds.lower, x1_bounds.lower, x2_bounds.lower),
        upper_corner=(x0_bounds.upper, x1_bounds.upper, x2_bounds.upper),
    )


def _create_transfer_table(
    *,
    palette: color_palettes.SequentialPalette,
    opacity_ramp: OpacityRamp,
    shortest_length: float,
) -> volume_scene.TransferTable:
    value_bounds = (palette.value_bounds.lower, palette.value_bounds.upper)
    table_positions = numpy.linspace(0.0, 1.0, NUM_TABLE_ENTRIES)
    max_extinction = opacity_ramp.max_optical_depth / shortest_length
    return volume_scene.TransferTable(
        value_bounds=value_bounds,
        ## the last channel is matplotlib's own opacity, which `opacity_ramp` replaces
        colors=palette.mpl_cmap(table_positions)[:, :3],
        extinctions=max_extinction * table_positions**opacity_ramp.exponent,
    )


def _create_palette(
    *,
    sfield_3d: field_models.ScalarField_3D,
    palette_config: add_color.SequentialPaletteConfig,
    colorbar_bounds: bounds_types.IncreasingBounds | None,
) -> color_palettes.SequentialPalette:
    """Create a palette that spans `colorbar_bounds`, or else the smallest and largest value of the field."""
    sarray_3d = field_models.extract_3d_sarray(
        sfield_3d=sfield_3d,
        param_name="<sfield_3d>",
    )
    validate_arrays.ensure_finite_array(
        array=sarray_3d,
        param_name="<sfield_3d>",
    )
    min_value = float(numpy.min(sarray_3d))
    max_value = float(numpy.max(sarray_3d))
    if colorbar_bounds is None:
        if min_value == max_value:
            raise ValueError(
                f"every value of `<sfield_3d>` is {min_value}, so its colours and opacity have no range to span;"
                " pass `colorbar_bounds`.",
            )
        value_bounds = bounds_types.IncreasingBounds(
            lower=min_value,
            upper=max_value,
        )
    else:
        validate_types.ensure_type(
            param=colorbar_bounds,
            param_name="<colorbar_bounds>",
            valid_types=bounds_types.IncreasingBounds,
        )
        if (max_value < colorbar_bounds.lower) or (min_value > colorbar_bounds.upper):
            raise ValueError(
                f"`colorbar_bounds` does not overlap with the values of `<sfield_3d>`, which run from {min_value}"
                f" to {max_value}; got `{colorbar_bounds}`.",
            )
        value_bounds = colorbar_bounds
    return color_palettes.SequentialPalette.from_name(
        palette_name=palette_config.palette_name,
        palette_bounds=palette_config.palette_bounds,
        value_bounds=value_bounds,
    )


def _compute_picture_shape(
    *,
    panel: manage_figure.Panel,
    num_pixels: int,
) -> tuple[int, int]:
    """Return the number of pixels along the width and height of a picture that fills `panel`; the longer side has `num_pixels`."""
    validate_types.ensure_finite_int(
        param=num_pixels,
        param_name="<num_pixels>",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    panel_box = panel.get_window_extent()
    pixels_per_length = num_pixels / max(panel_box.width, panel_box.height)
    num_pixels_x = max(1, round(pixels_per_length * panel_box.width))
    num_pixels_z = max(1, round(pixels_per_length * panel_box.height))
    return num_pixels_x, num_pixels_z


def _draw_picture(
    *,
    panel: manage_figure.Panel,
    picture: scene_types.FloatArray,
) -> None:
    """Fill `panel` with a rendered picture, and hide its axes: the edges of a picture do not measure positions in the domain."""
    num_pixels_z, num_pixels_x, _ = picture.shape
    ## the first row of a picture is its top, and the first row of an array is drawn at the bottom
    flipped_picture = numpy.clip(picture[::-1], 0.0, 1.0)
    red, green, blue = [
        cast(plot_data.Array2D, flipped_picture[:, :, _channel_index]) for _channel_index in range(3)
    ]
    plot_data.plot_2d_rgb_image(
        panel=panel,
        rgb_image=plot_data.RGBImage(
            red=red,
            green=green,
            blue=blue,
        ),
        array_axes=plot_data.ArrayAxes(
            data_format="ij",
            axis0_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=float(num_pixels_z),
            ),
            axis1_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=0.0,
                upper=float(num_pixels_x),
            ),
        ),
    )
    panel.set_axis_off()


##
## === SCENE AND CAMERA
##


def create_3d_sfield_scene(
    sfield_3d: field_models.ScalarField_3D,
    *,
    palette: color_palettes.SequentialPalette,
    opacity_ramp: OpacityRamp = DEFAULT_OPACITY_RAMP,
    background_color: RGBColor = WHITE,
    wireframe_color: RGBColor | None = BLACK,
    line_width_fraction: float = DEFAULT_LINE_WIDTH_FRACTION,
) -> volume_scene.VolumeScene:
    """
    Create a scene that volume renders a 3D scalar field over its own domain, to open in a window or save as a picture.

    Parameters
    ---
    - `palette`:
        Its bounds are the values that are clear and most opaque; a value outside them looks like the nearest bound.

    - `wireframe_color`:
        Colour of the lines along the edges of the domain; `None` draws none.

    - `line_width_fraction`:
        Positive; width of those lines, relative to the diagonal of the domain.
    """
    sarray_3d = field_models.extract_3d_sarray(
        sfield_3d=sfield_3d,
        param_name="<sfield_3d>",
    )
    validate_types.ensure_type(
        param=palette,
        param_name="<palette>",
        valid_types=color_palettes.SequentialPalette,
    )
    if wireframe_color is None:
        domain_wireframe = None
    else:
        domain_wireframe = wireframe.Wireframe(
            line_width=line_width_fraction * math.hypot(*sfield_3d.domain.domain_lengths),
            color=wireframe_color,
        )
    return volume_scene.VolumeScene(
        values=sarray_3d,
        box=_create_box(sfield_3d.domain),
        transfer_table=_create_transfer_table(
            palette=palette,
            opacity_ramp=opacity_ramp,
            shortest_length=min(sfield_3d.domain.domain_lengths),
        ),
        backdrop=backdrop.create_solid_backdrop(background_color),
        wireframe=domain_wireframe,
    )


def create_domain_camera(
    uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
    *,
    num_pixels_x: int,
    num_pixels_z: int,
    azimuth: float = DEFAULT_AZIMUTH,
    elevation: float = DEFAULT_ELEVATION,
) -> scene_types.OrbitalCamera:
    """Create a camera that looks at the centre of the domain, from far enough away to see all of it; angles are in radians."""
    domain_models.ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name="<uniform_grid_domain_3d>",
    )
    x0_bounds, x1_bounds, x2_bounds = uniform_grid_domain_3d.domain_bounds
    diagonal_length = math.hypot(*uniform_grid_domain_3d.domain_lengths)
    distance = CAMERA_DISTANCE_FRACTION * diagonal_length
    ## the domain fits inside a ball around its centre, which this angle just covers from any side
    ball_angle = 2.0 * math.asin(0.5 * diagonal_length / distance)
    ## the angle is measured vertically, so a picture that is taller than it is wide needs a larger one
    aspect_ratio = min(1.0, num_pixels_x / num_pixels_z)
    return scene_types.OrbitalCamera(
        target=(
            0.5 * (x0_bounds.lower + x0_bounds.upper),
            0.5 * (x1_bounds.lower + x1_bounds.upper),
            0.5 * (x2_bounds.lower + x2_bounds.upper),
        ),
        distance=distance,
        azimuth=azimuth,
        elevation=elevation,
        field_of_view=2.0 * math.atan(math.tan(0.5 * ball_angle) / aspect_ratio),
        num_pixels_x=num_pixels_x,
        num_pixels_z=num_pixels_z,
    )


##
## === PLOT SCALAR FIELDS
##


def plot_3d_sfield(
    sfield_3d: field_models.ScalarField_3D,
    *,
    panel: manage_figure.Panel,
    palette_config: add_color.SequentialPaletteConfig | None = None,
    colorbar_bounds: bounds_types.IncreasingBounds | None = None,
    opacity_ramp: OpacityRamp = DEFAULT_OPACITY_RAMP,
    add_colorbar: bool = True,
    colorbar_side: box_positions.Positions.PositionLike = box_positions.Positions.Side.Right,
    azimuth: float = DEFAULT_AZIMUTH,
    elevation: float = DEFAULT_ELEVATION,
    num_pixels: int = 600,
    num_passes: int = 4,
) -> color_palettes.SequentialPalette:
    """
    Volume render a 3D scalar field onto a panel, with its label on the colorbar; return the palette it was drawn through.

    The colorbar shows the colour of each value before opacity. Low values are nearly clear, so they
    look paler in the picture than on the bar. For a window, an animation, or a custom view, use
    `create_3d_sfield_scene` and `create_domain_camera`.

    Parameters
    ---
    - `palette_config`:
        Sequential only, since opacity rises from the lower bound to the upper one. `None` uses
        `cmr.arctic_r`, the reverse of the default in 2D, whose high values would be white on white.

    - `colorbar_bounds`:
        The values that are clear and most opaque; a value outside them looks like the nearest bound.
        `None` uses the smallest and largest value of the field.

    - `azimuth`, `elevation`:
        Where to look from, in radians.

    - `num_pixels`:
        Along the longer side of the picture, which has the shape of the panel.

    - `num_passes`:
        Number of renders that are averaged; more give smoother edges and take longer.
    """
    if palette_config is None:
        palette_config = add_color.SequentialPaletteConfig(palette_name=DEFAULT_PALETTE_NAME)
    validate_types.ensure_type(
        param=palette_config,
        param_name="<palette_config>",
        valid_types=add_color.SequentialPaletteConfig,
    )
    palette = _create_palette(
        sfield_3d=sfield_3d,
        palette_config=palette_config,
        colorbar_bounds=colorbar_bounds,
    )
    num_pixels_x, num_pixels_z = _compute_picture_shape(
        panel=panel,
        num_pixels=num_pixels,
    )
    scene = create_3d_sfield_scene(
        sfield_3d,
        palette=palette,
        opacity_ramp=opacity_ramp,
    )
    orbital_camera = create_domain_camera(
        sfield_3d.domain,
        num_pixels_x=num_pixels_x,
        num_pixels_z=num_pixels_z,
        azimuth=azimuth,
        elevation=elevation,
    )
    picture = render_pictures.render_picture(
        scene,
        orbital_camera=orbital_camera,
        num_passes=num_passes,
    )
    _draw_picture(
        panel=panel,
        picture=picture,
    )
    if add_colorbar:
        colorbar_label = latex_labels.LatexLabel(content=sfield_3d.latex_label)
        add_color.add_colorbar(
            panels=panel,
            palette=palette,
            label=colorbar_label.label,
            colorbar_side=colorbar_side,
            colorbar_length_fraction=COLORBAR_LENGTH_FRACTION,
        )
    return palette


## } MODULE
