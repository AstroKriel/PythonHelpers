## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## personal (remote)
from heimdall import bounds_types
from huginn import manage_log
from saga import (
    add_color,
    annotate_panel,
    box_positions,
    manage_figure,
    style_figure,
)

## local
from jormi.ww_fields.uniform_grid.fields_2d import plot_fields
from jormi.ww_fields.uniform_grid.fields_3d import (
    compute_spectra,
    domain_models,
    field_models,
    slice_fields,
)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class PlaneWave:
    """`amplitude * cos(2 pi n_i x_i)` in a box of unit length, where `n_i` are the `mode_numbers`."""

    mode_numbers: tuple[int, int, int]
    amplitude: float


##
## === EXACT SPECTRUM
##


def compute_wave_spectrum(
    *,
    plane_waves: list[PlaneWave],
    k_bin_centers: NDArray[Any],
) -> NDArray[Any]:
    """A wave of amplitude `A` puts its mean square, `A^2 / 2`, into the shell nearest to its `|n|`."""
    power_spectrum = numpy.zeros_like(k_bin_centers)
    for plane_wave in plane_waves:
        wave_k_magnitude = numpy.linalg.norm(plane_wave.mode_numbers)
        shell_index = numpy.argmin(numpy.abs(k_bin_centers - wave_k_magnitude))
        power_spectrum[shell_index] += 0.5 * plane_wave.amplitude**2
    return power_spectrum


##
## === PLANE WAVE SPECTRUM TEST
##


class TestPlaneWaveSpectrum:
    """
    Measure the power spectrum of a sum of plane waves.

    All of the power sits in the shells of those waves, so the measured spectrum must match the exact one to round-off,
    in the shells that hold a wave and in those that hold none.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.num_cells: int = 128
        ## the waves point along and across the axes, and are weaker the smaller they are
        self.plane_waves: list[PlaneWave] = [
            PlaneWave(
                mode_numbers=(2, 1, 0),
                amplitude=1.0,
            ),
            PlaneWave(
                mode_numbers=(0, 4, 3),
                amplitude=0.5,
            ),
            PlaneWave(
                mode_numbers=(6, -6, 5),
                amplitude=0.25,
            ),
            PlaneWave(
                mode_numbers=(12, 9, -12),
                amplitude=0.125,
            ),
        ]
        ## pass criterion: the largest error in any shell, relative to the total power
        self.max_error: float = 1e-12

    def run(
        self,
    ) -> None:
        domain = self._build_domain()
        wave_sfield = self._generate_wave_sfield(domain)
        measured_spectrum = compute_spectra.compute_isotropic_power_spectrum_field(wave_sfield)
        expected_power = compute_wave_spectrum(
            plane_waves=self.plane_waves,
            k_bin_centers=measured_spectrum.k_bin_centers_1d,
        )
        power_errors = numpy.abs(measured_spectrum.power_spectrum_1d - expected_power)
        largest_error = float(numpy.max(power_errors) / numpy.sum(expected_power))
        manage_log.log_note(f"largest error in any shell = {largest_error:.1e} of the total power")
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        self._plot_wave_slice(
            panel=panel_grid[0, 0],
            wave_sfield=wave_sfield,
        )
        self._plot_wave_spectrum(
            panel=panel_grid[0, 1],
            k_bin_centers=measured_spectrum.k_bin_centers_1d,
            measured_power=measured_spectrum.power_spectrum_1d,
            expected_power=expected_power,
        )
        ## save before asserting, so a fail stays inspectable
        figure_path = Path(__file__).parent / "plane_wave_spectrum.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        assert largest_error < self.max_error, (
            f"the largest error is {largest_error:.1e} of the total power; expected less than {self.max_error:.1e}."
        )
        manage_log.log_outcome(
            "Plane wave spectrum: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _build_domain(
        self,
    ) -> domain_models.UniformGridDomain_3D:
        unit_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=1.0,
        )
        return domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            resolution=(self.num_cells, self.num_cells, self.num_cells),
            domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
        )

    def _generate_wave_sfield(
        self,
        domain: domain_models.UniformGridDomain_3D,
    ) -> field_models.ScalarField_3D:
        x0_centers, x1_centers, x2_centers = domain.cell_centers
        x0_grid, x1_grid, x2_grid = numpy.meshgrid(
            x0_centers,
            x1_centers,
            x2_centers,
            indexing="ij",
        )
        sarray_3d = numpy.zeros(domain.resolution)
        for plane_wave in self.plane_waves:
            n0, n1, n2 = plane_wave.mode_numbers
            phase = 2.0 * numpy.pi * (n0 * x0_grid + n1 * x1_grid + n2 * x2_grid)
            sarray_3d += plane_wave.amplitude * numpy.cos(phase)
        return field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=sarray_3d,
            uniform_grid_domain_3d=domain,
            field_name="wave_sum",
            latex_label=r"f",
        )

    def _plot_wave_slice(
        self,
        *,
        panel: manage_figure.Panel,
        wave_sfield: field_models.ScalarField_3D,
    ) -> None:
        wave_slice = slice_fields.slice_3d_sfield(
            wave_sfield,
            out_of_plane_axis=2,
            slice_index=0,
        )
        plot_fields.plot_2d_sfield(
            wave_slice,
            panel=panel,
            palette_config=add_color.SequentialPaletteConfig(palette_name="cmr.arctic"),
            add_colorbar=False,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=rf"$f$: sum of {len(self.plane_waves)} plane waves",
            y_alignment=box_positions.Positions.Side.Top,
            box_alpha=0.8,
        )

    def _plot_wave_spectrum(
        self,
        *,
        panel: manage_figure.Panel,
        k_bin_centers: NDArray[Any],
        measured_power: NDArray[Any],
        expected_power: NDArray[Any],
    ) -> None:
        """The exact power as stems, with the measured power on top; the other shells hold nothing but round-off."""
        holds_wave = expected_power > 0.0
        largest_empty_power = float(numpy.max(measured_power[~holds_wave]))
        log10_k_values = numpy.log10(k_bin_centers[holds_wave])
        log10_empty_power = float(numpy.log10(largest_empty_power))
        log10_power_bounds = (-4.0, 0.5)
        panel.vlines(
            x=log10_k_values,
            ymin=log10_power_bounds[0],
            ymax=numpy.log10(expected_power[holds_wave]),
            color="black",
        )
        panel.plot(
            log10_k_values,
            numpy.log10(measured_power[holds_wave]),
            marker="o",
            ls="",
            color="orangered",
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.95,
            y_pos_fraction=0.75,
            label=rf"all other $k$: $\log_{{10}}(E) \leq {log10_empty_power:.1f}$",
            x_alignment=box_positions.Positions.Side.Right,
        )
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["-", "o"],
            labels=[r"exact spectrum of $f$", "measured"],
            colors=["black", "orangered"],
        )
        panel.set_xlim((-0.1, 1.9))
        panel.set_ylim(log10_power_bounds)
        panel.set_xlabel(r"$\log_{10}(k)$")
        panel.set_ylabel(r"$\log_{10}(E)$")
        manage_figure.place_axis_labels(
            panel=panel,
            y_label_side=box_positions.Positions.Side.Right,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestPlaneWaveSpectrum()
    test.run()

## } V-TEST
