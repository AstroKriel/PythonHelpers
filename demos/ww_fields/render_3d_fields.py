## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.views import render_pictures
from huginn import manage_log

## local
from jormi.ww_arrays.uniform_grid.farrays_3d import filter_farrays, generate_farrays
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
    render_fields,
)
from jormi.ww_plots import color_palettes
from jormi.ww_types import bounds_types

##
## === CONSTANTS
##

OUTPUT_DIR = Path(__file__).parent
SEED = 9
NUM_CELLS = 192
## the largest structures fit into the domain this many times
MIN_MODE_NUMBER = 3.0
LOG_DENSITY_SCATTER = 1.2
## a cut-out that is twice as long as it is wide
CELL_RANGE = (
    slice(0, NUM_CELLS),
    slice(0, NUM_CELLS // 2),
    slice(0, NUM_CELLS // 2),
)
PALETTE = color_palettes.SequentialPalette.from_name(
    palette_name="cmr.arctic_r",
    palette_bounds=bounds_types.IncreasingBounds(
        lower=0.1,
        upper=1.0,
    ),
    value_bounds=bounds_types.IncreasingBounds(
        lower=-1.0,
        upper=4.0,
    ),
)
NUM_PASSES = 4

##
## === DEMO DATA
##


def generate_log_density() -> field_models.ScalarField_3D:
    """Generate the logarithm of a lognormal density with a Kolmogorov spectrum, in a cube."""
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
        sarray_3d=LOG_DENSITY_SCATTER * sarray_3d / numpy.std(sarray_3d),
        uniform_grid_domain_3d=domain,
        field_name="log_density",
        latex_label=r"\ln(\rho / \rho_0)",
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
    log_density = generate_log_density()
    sfields_3d = {
        "cube": log_density,
        "long-box": cut_out_long_box(log_density),
    }
    for domain_name, sfield_3d in sfields_3d.items():
        manage_log.log_task(f"rendering {domain_name}")
        picture_path = OUTPUT_DIR / f"3d-field-domain={domain_name}.png"
        render_pictures.save_picture(
            render_pictures.render_picture(
                render_fields.create_3d_sfield_scene(
                    sfield_3d,
                    palette=PALETTE,
                ),
                camera=render_fields.create_domain_camera(
                    sfield_3d.domain,
                    num_pixels_x=800,
                    num_pixels_z=600,
                ),
                num_passes=NUM_PASSES,
            ),
            file_path=picture_path,
        )
        manage_log.log_outcome(
            f"saved {picture_path}",
            status=manage_log.OutcomeStatus.SUCCESS,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
