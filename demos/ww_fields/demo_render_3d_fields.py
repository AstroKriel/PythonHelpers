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
from typing import cast

## third-party
import numpy

## personal
from heimdall import bounds_types
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.views import (
    camera_info,
    choose_view,
    render_pictures,
)
from hlidskjalf.views.choose_view import Views
from huginn import manage_log
from saga import (
    add_color,
    color_palettes,
    manage_figure,
    plot_data,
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
DOMAIN_NAMES = ("cube",) if SAVE_TO_GALLERY else ("cube", "long-box")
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
PALETTE = color_palettes.SequentialPalette.from_name(
    palette_name="cmr.sunburst_r",
    palette_bounds=bounds_types.IncreasingBounds(
        lower=0.05,
        upper=0.9,
    ),
    value_bounds=bounds_types.IncreasingBounds(
        lower=-1.0,
        upper=3.5,
    ),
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
## === PICTURE WITH A COLORBAR
##


def save_picture_with_colorbar(
    picture: FloatArray,
    *,
    label: str,
    figure_path: Path,
) -> None:
    """Save a rendered picture with the colorbar of `PALETTE` on its left."""
    num_pixels_z, num_pixels_x, _ = picture.shape
    figure, panel = manage_figure.create_figure(
        figure_layout=style_figure.HALF_PAGE_FIGURE_LAYOUT,
        panel_aspect_ratio=1.0,
    )
    ## the first row of a picture is its top, and the first row of an array is drawn at the bottom
    flipped_picture = numpy.clip(picture[::-1], 0.0, 1.0)
    channels = [cast(plot_data.Array2D, flipped_picture[:, :, _index]) for _index in range(3)]
    plot_data.plot_2d_rgb_image(
        panel=panel,
        rgb_image=plot_data.RGBImage(
            red=channels[0],
            green=channels[1],
            blue=channels[2],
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
    add_color.add_colorbar(
        panels=panel,
        palette=PALETTE,
        label=label,
        colorbar_side="left",
        colorbar_length_fraction=0.8,
    )
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=figure_path,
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
        scene = render_fields.create_3d_sfield_scene(
            sfield_3d,
            palette=PALETTE,
        )
        camera = render_fields.create_domain_camera(
            sfield_3d.domain,
            num_pixels_x=NUM_PIXELS,
            num_pixels_z=NUM_PIXELS,
            azimuth=AZIMUTH,
            elevation=ELEVATION,
        )
        scene_name = f"3d-field-domain={domain_name}"
        if VIEW is Views.SNAPSHOT:
            picture = render_pictures.render_picture(
                scene,
                camera=camera,
                num_passes=NUM_PASSES,
            )
            save_picture_with_colorbar(
                picture,
                label=f"${sfield_3d.latex_label}$",
                figure_path=OUTPUT_DIR / f"{scene_name}.png",
            )
        else:
            last_camera = choose_view.show_scene(
                scene,
                camera=camera,
                view=VIEW,
                output_dir=OUTPUT_DIR,
                scene_name=scene_name,
                num_passes=NUM_PASSES,
                show_camera_info=SHOW_CAMERA_INFO,
            )
            if VIEW is Views.INTERACTIVE:
                manage_log.log_note("the window was left at this view:")
                manage_log.log_return(camera_info.format_camera_lines(last_camera))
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
