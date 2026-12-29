## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from jormi.ww_arrays.uniform_grid import _compute_mode_numbers

## mixed even and odd axes, so layout mistakes on either parity show up
_RESOLUTION = (6, 7, 5)
_PLANE_WAVE_MODE_NUMBERS = (2, -3, 1)

##
## === TEST SUITES
##


class TestComputeModeNumberGrids(unittest.TestCase):

    def test_returns_one_grid_per_axis_with_resolution_shape(
        self,
    ) -> None:
        mode_number_grids = _compute_mode_numbers.compute_mode_number_grids(_RESOLUTION)
        self.assertEqual(
            len(mode_number_grids),
            len(_RESOLUTION),
        )
        for mode_number_grid in mode_number_grids:
            self.assertEqual(
                mode_number_grid.shape,
                _RESOLUTION,
            )

    def test_plane_wave_peaks_where_grids_hold_its_mode_numbers(
        self,
    ) -> None:
        cell_index_grids = numpy.indices(_RESOLUTION)
        phase_grid = sum(
            2.0 * numpy.pi * _mode_number * _cell_index_grid / _num_cells for _mode_number, _cell_index_grid,
            _num_cells in zip(_PLANE_WAVE_MODE_NUMBERS, cell_index_grids, _RESOLUTION)
        )
        plane_wave_grid = numpy.exp(1j * phase_grid)
        peak_index = numpy.unravel_index(
            numpy.argmax(numpy.abs(numpy.fft.fftn(plane_wave_grid))),
            _RESOLUTION,
        )
        mode_number_grids = _compute_mode_numbers.compute_mode_number_grids(_RESOLUTION)
        peak_mode_numbers = tuple(
            int(_mode_number_grid[peak_index]) for _mode_number_grid in mode_number_grids
        )
        self.assertEqual(
            peak_mode_numbers,
            _PLANE_WAVE_MODE_NUMBERS,
        )

    def test_non_tuple_resolution_is_rejected(
        self,
    ) -> None:
        with self.assertRaises((TypeError, ValueError)):
            _compute_mode_numbers.compute_mode_number_grids([6, 7, 5])  # pyright: ignore[reportArgumentType]


class TestComputeCenteredModeNumberGrids(unittest.TestCase):

    def test_zero_mode_sits_at_half_resolution(
        self,
    ) -> None:
        centered_mode_number_grids = _compute_mode_numbers.compute_centered_mode_number_grids(_RESOLUTION)
        center_index = tuple(_num_cells // 2 for _num_cells in _RESOLUTION)
        for centered_mode_number_grid in centered_mode_number_grids:
            self.assertEqual(
                centered_mode_number_grid[center_index],
                0.0,
            )

    def test_matches_cell_index_minus_half_resolution(
        self,
    ) -> None:
        centered_mode_number_grids = _compute_mode_numbers.compute_centered_mode_number_grids(_RESOLUTION)
        cell_index_grids = numpy.indices(_RESOLUTION)
        for axis_index, centered_mode_number_grid in enumerate(centered_mode_number_grids):
            numpy.testing.assert_array_equal(
                centered_mode_number_grid,
                cell_index_grids[axis_index] - _RESOLUTION[axis_index] // 2,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
