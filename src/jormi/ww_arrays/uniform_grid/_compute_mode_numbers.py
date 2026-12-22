## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_validation import validate_types

##
## === PUBLIC FUNCTIONS
##


def compute_mode_number_grids(
    resolution: tuple[int, ...],
) -> tuple[NDArray[Any], ...]:
    """
    Return one grid of integer mode numbers per axis, in FFT order: 0, 1, ..., then the
    negative modes, matching the layout of `numpy.fft.fftn`.
    """
    validate_types.ensure_tuple_of_ints(
        param=resolution,
        param_name="<resolution>",
    )
    mode_numbers_per_axis = [numpy.fft.fftfreq(_num_cells) * _num_cells for _num_cells in resolution]
    mode_number_grids = tuple(
        numpy.meshgrid(
            *mode_numbers_per_axis,
            indexing="ij",
        ),
    )
    return mode_number_grids


def compute_centered_mode_number_grids(
    resolution: tuple[int, ...],
) -> tuple[NDArray[Any], ...]:
    """
    Return one grid of integer mode numbers per axis, shifted so k = 0 sits at index n // 2,
    matching the layout of `numpy.fft.fftshift(numpy.fft.fftn(...))`.
    """
    mode_number_grids = compute_mode_number_grids(resolution)
    centered_mode_number_grids = tuple(
        numpy.fft.fftshift(_mode_number_grid) for _mode_number_grid in mode_number_grids
    )
    return centered_mode_number_grids


## } MODULE
