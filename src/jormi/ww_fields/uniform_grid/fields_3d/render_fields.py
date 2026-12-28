## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
from dataclasses import dataclass
from typing import TypeAlias

## third-party
import numpy

## personal
from hlidskjalf import backdrop, scene_types
from hlidskjalf.scenes.volumes import volume_scene, wireframe

## local
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_plots import color_palettes
from jormi.ww_validation import validate_types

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
    azimuth: float = 0.6,
    elevation: float = 0.4,
) -> scene_types.OrbitCamera:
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
    return scene_types.OrbitCamera(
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


## } MODULE
