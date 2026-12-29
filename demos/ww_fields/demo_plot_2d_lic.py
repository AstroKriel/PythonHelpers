## { SCRIPT
"""
Draw the lines of a random 2D magnetic field over its strength with a line integral convolution (LIC), for three lengths.

Run it with `uv run demos/ww_fields/demo_plot_2d_lic.py`; the picture is saved next to it. To make the one in `gallery/`, which shows only the longest strokes, set `SAVE_TO_GALLERY` first. Each panel uses another `stroke_multiple`: the length of the strokes, as a multiple of the correlation length of the field.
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
from huginn import manage_log
from saga import (
    add_color,
    manage_figure,
    style_figure,
)

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import filter_farrays, generate_farrays
from jormi.ww_fields.uniform_grid.fields_2d import (
    compute_lic,
    compute_spectra,
    domain_models,
    field_models,
    plot_fields,
)

##
## === CONSTANTS
##

SAVE_TO_GALLERY = False  # `True` saves a single panel to `gallery/`
OUTPUT_DIR = Path(__file__).parents[2] / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
## the README shows the panel at half the width of the page
FIGURE_LAYOUT = style_figure.HALF_PAGE_FIGURE_LAYOUT if SAVE_TO_GALLERY else style_figure.FULL_PAGE_FIGURE_LAYOUT
SEED = 3
NUM_CELLS = 256
## the largest structures fit into the domain this many times
MIN_MODE_NUMBER = 2.0
STROKE_MULTIPLES = (1.0,) if SAVE_TO_GALLERY else (0.1, 0.5, 1.0)
PALETTE_CONFIG = add_color.SequentialPaletteConfig(
    palette_name="cmr.arctic",
    palette_bounds=bounds_types.IncreasingBounds(
        lower=0.2,
        upper=1.0,
    ),
)

##
## === DEMO DATA
##


def generate_magnetic_field() -> field_models.VectorField_2D:
    """Generate a divergence-free field in the plane, from a slice of a random potential."""
    unit_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    domain = domain_models.UniformGridDomain_2D(
        periodicity=(True, True),
        resolution=(NUM_CELLS, NUM_CELLS),
        domain_bounds=(unit_bounds, unit_bounds),
    )
    ## the generators draw from the shared random state of numpy
    numpy.random.seed(SEED)
    resolution_3d = (NUM_CELLS, NUM_CELLS, NUM_CELLS)
    random_sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
        resolution=resolution_3d,
        spectrum_exponent=-7.0,
    )
    potential_sarray_3d = filter_farrays.compute_bandpass_filtered_sarray(
        sarray_3d=random_sarray_3d,
        resolution_3d=resolution_3d,
        k_min=MIN_MODE_NUMBER,
        k_max=float(NUM_CELLS),  # beyond the smallest waves on the grid, so none of those are lost
    )
    potential_sarray_2d = potential_sarray_3d[:, :, 0]
    x0_gradient = numpy.roll(potential_sarray_2d, -1, axis=0) - numpy.roll(potential_sarray_2d, 1, axis=0)
    x1_gradient = numpy.roll(potential_sarray_2d, -1, axis=1) - numpy.roll(potential_sarray_2d, 1, axis=1)
    varray_2d = numpy.stack([x1_gradient, -x0_gradient])
    squared_strength = numpy.sum(varray_2d**2, axis=0)
    rms_strength = numpy.sqrt(numpy.mean(squared_strength))
    return field_models.VectorField_2D.from_2d_varray(
        varray_2d=varray_2d / rms_strength,
        uniform_grid_domain_2d=domain,
        field_name="magnetic",
        latex_label=r"\vec{b}",
    )


def compute_strength(
    vfield_2d: field_models.VectorField_2D,
) -> field_models.ScalarField_2D:
    varray_2d = field_models.extract_2d_varray(vfield_2d)
    return field_models.ScalarField_2D.from_2d_sarray(
        sarray_2d=numpy.linalg.norm(varray_2d, axis=0),
        uniform_grid_domain_2d=vfield_2d.domain,
        field_name="magnetic_strength",
        latex_label=r"|\vec{b}| / b_\mathrm{rms}",
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    magnetic_vfield = generate_magnetic_field()
    strength_sfield = compute_strength(magnetic_vfield)
    correlation_length = compute_spectra.compute_correlation_length(magnetic_vfield)
    manage_log.log_note(f"correlation length: {correlation_length:.3f} of the domain")
    num_panels = len(STROKE_MULTIPLES)
    figure, panel_grid = manage_figure.create_figure_grid(
        num_panel_rows=1,
        num_panel_cols=num_panels,
        figure_layout=FIGURE_LAYOUT,
        panel_aspect_ratio=1.0,
        share_y_axis=True,
    )
    for panel_index, multiple in enumerate(STROKE_MULTIPLES):
        panel = panel_grid[0, panel_index]
        is_last_panel = panel_index == num_panels - 1
        lic_sfield = compute_lic.compute_lic_sfield(magnetic_vfield, stroke_multiple=multiple)
        plot_fields.plot_2d_sfield(
            strength_sfield,
            panel=panel,
            palette_config=PALETTE_CONFIG,
            texture_sfield_2d=lic_sfield,
            add_colorbar=is_last_panel,
        )
        panel.set_xticks([0.2, 0.4, 0.6, 0.8])
        if num_panels > 1:
            panel.set_title(f"multiple = {multiple}")
        if panel_index > 0:
            panel.set_ylabel("")
    figure_path = OUTPUT_DIR / "2d-field-lic.png"
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=figure_path,
    )
    manage_log.log_outcome(
        f"saved {figure_path}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
