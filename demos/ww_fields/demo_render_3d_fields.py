## { SCRIPT
"""
Volume render a 3D scalar field over two domains, a cube and a long box: save pictures, explore them in a window, or save animations that go around them.

The pictures have a colorbar, which shows the colour of each value before opacity: low values are clear, so they look paler in the picture than on the bar.

Run it with `uv run demos/ww_fields/demo_render_3d_fields.py`; `VIEW` chooses what it does, and the files are saved next to it. To make the picture in `gallery/`, which shows only the cube, choose the snapshot and set `SAVE_TO_GALLERY`. The window needs `pygame-ce`, which `uv sync --extra interactive` adds. When a window closes, the script prints the view it was left at; its angles can be pasted into `AZIMUTH` and `ELEVATION`.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from heimdall import bounds_types
from hlidskjalf.views import camera_info, choose_view
from hlidskjalf.views.choose_view import Views
from huginn import manage_log
from saga import (
    add_color,
    color_palettes,
    manage_figure,
    style_figure,
)

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import filter_farrays, generate_farrays
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
    render_fields,
)

##
## === CONSTANTS
##

## pictures, a window to explore, or animations; see `Views`
VIEW: Views = Views.SNAPSHOT
## write the view in the top left corner of the window or the animation
SHOW_CAMERA_INFO = False
SAVE_TO_GALLERY = False  # `True` saves a larger version of the cube to `gallery/`
OUTPUT_DIR = Path(__file__).parents[2] / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS = 1200 if SAVE_TO_GALLERY else 600  # along each side of the picture
DOMAIN_NAMES = ("cube", ) if SAVE_TO_GALLERY else ("cube", "long-box")
## where to look from, in radians
AZIMUTH = 0.6
ELEVATION = 0.4
SEED = 9
NUM_CELLS = 192
## the largest structures fit into the domain this many times
MIN_MODE_NUMBER = 3.0
## a cut-out that is twice as long as it is wide
CELL_RANGE = (
    slice(0, NUM_CELLS),
    slice(0, NUM_CELLS // 2),
    slice(0, NUM_CELLS // 2),
)
PALETTE_CONFIG = add_color.SequentialPaletteConfig(
    palette_name="cmr.sunburst_r",
    palette_bounds=bounds_types.IncreasingBounds(
        lower=0.05,
        upper=0.9,
    ),
)
COLORBAR_BOUNDS = bounds_types.IncreasingBounds(
    lower=-1.0,
    upper=3.5,
)
NUM_PASSES = 4

##
## === DEMO DATA
##


def generate_sfield() -> field_models.ScalarField_3D:
    """Generate a random field with a Kolmogorov spectrum, in a cube; its standard deviation is 1."""
    unit_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    domain = domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=(NUM_CELLS, NUM_CELLS, NUM_CELLS),
        domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
    )
    ## the generators draw from the shared random state of numpy
    numpy.random.seed(SEED)
    sarray_3d = filter_farrays.compute_bandpass_filtered_sarray(
        sarray_3d=generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=domain.resolution,
            spectrum_exponent=-5.0 / 3.0,
        ),
        resolution_3d=domain.resolution,
        k_min=MIN_MODE_NUMBER,
        k_max=float(NUM_CELLS),  # beyond the smallest waves on the grid, so none of those are lost
    )
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d / numpy.std(sarray_3d),
        uniform_grid_domain_3d=domain,
        field_name="f",
        latex_label="f",
    )


def cut_out_long_box(
    sfield_3d: field_models.ScalarField_3D,
) -> field_models.ScalarField_3D:
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=field_models.extract_3d_sarray(sfield_3d)[CELL_RANGE],
        uniform_grid_domain_3d=domain_models.Subdomain_3D(
            full_domain=sfield_3d.domain,
            cell_range=CELL_RANGE,
        ),
        field_name=sfield_3d.field_name,
        latex_label=sfield_3d.latex_label,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    cube_sfield = generate_sfield()
    sfields_3d = {
        "cube": cube_sfield,
        "long-box": cut_out_long_box(cube_sfield),
    }
    for domain_name in DOMAIN_NAMES:
        sfield_3d = sfields_3d[domain_name]
        manage_log.log_task(f"rendering {domain_name}; view: {VIEW.value}")
        scene_name = f"3d-field-domain={domain_name}"
        if VIEW is Views.SNAPSHOT:
            figure, panel = manage_figure.create_figure(
                figure_layout=style_figure.HALF_PAGE_FIGURE_LAYOUT,
                panel_aspect_ratio=1.0,
            )
            render_fields.plot_3d_sfield(
                sfield_3d,
                panel=panel,
                palette_config=PALETTE_CONFIG,
                colorbar_bounds=COLORBAR_BOUNDS,
                colorbar_side="left",
                azimuth=AZIMUTH,
                elevation=ELEVATION,
                num_pixels=NUM_PIXELS,
                num_passes=NUM_PASSES,
            )
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=OUTPUT_DIR / f"{scene_name}.png",
            )
        else:
            ## a window and an animation show the scene by itself, without a figure around it
            palette = color_palettes.SequentialPalette.from_name(
                palette_name=PALETTE_CONFIG.palette_name,
                palette_bounds=PALETTE_CONFIG.palette_bounds,
                value_bounds=COLORBAR_BOUNDS,
            )
            scene = render_fields.create_3d_sfield_scene(
                sfield_3d,
                palette=palette,
            )
            orbital_camera = render_fields.create_domain_camera(
                sfield_3d.domain,
                num_pixels_x=NUM_PIXELS,
                num_pixels_z=NUM_PIXELS,
                azimuth=AZIMUTH,
                elevation=ELEVATION,
            )
            last_orbital_camera = choose_view.show_scene(
                scene,
                orbital_camera=orbital_camera,
                view=VIEW,
                output_dir=OUTPUT_DIR,
                scene_name=scene_name,
                num_passes=NUM_PASSES,
                show_camera_info=SHOW_CAMERA_INFO,
            )
            if VIEW is Views.INTERACTIVE:
                manage_log.log_note("the window was left at this view:")
                manage_log.log_return(camera_info.format_camera_lines(last_orbital_camera))
            else:
                manage_log.log_outcome(
                    f"saved the {VIEW.value} in {OUTPUT_DIR}",
                    status=manage_log.OutcomeStatus.SUCCESS,
                )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
