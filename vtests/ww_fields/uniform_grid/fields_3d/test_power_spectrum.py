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
    latex_labels,
    manage_figure,
    style_figure,
)

## local
from jormi import ww_lists
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays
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


@dataclass(frozen=True)
class PowerLaw:
    exponent: float
    label: str
    color: str


@dataclass(frozen=True)
class ShellSpectrum:
    """Expected power in each shell, and how far one random field is expected to scatter from it, relative to that power."""

    power_spectrum: NDArray[Any]
    relative_scatter: NDArray[Any]


##
## === EXACT SPECTRA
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


def compute_powerlaw_spectrum(
    *,
    exponent: float,
    k_bin_centers: NDArray[Any],
    num_cells: int,
) -> ShellSpectrum:
    """
    Add up the power of the modes in each shell, where a mode of the random field carries `|n|^(exponent - 2) / N^6` on average.

    The two modes `n` and `-n` of a real field are equal in size, so a shell of `M` modes averages over
    `M / 2` independent ones, which scatters its power by `sqrt(2 / M)`.
    """
    max_mode_number = num_cells // 2
    mode_numbers = numpy.arange(-max_mode_number, max_mode_number)
    n0_grid, n1_grid, n2_grid = numpy.meshgrid(
        mode_numbers,
        mode_numbers,
        mode_numbers,
        indexing="ij",
    )
    k_magnitudes = numpy.sqrt(n0_grid**2 + n1_grid**2 + n2_grid**2)
    shell_powers: list[float] = []
    shell_scatters: list[float] = []
    for k_bin_center in k_bin_centers:
        is_in_shell = (k_bin_center - 0.5 <= k_magnitudes) & (k_magnitudes < k_bin_center + 0.5)
        shell_k_magnitudes = k_magnitudes[is_in_shell]
        mode_powers = shell_k_magnitudes**(exponent - 2.0) / num_cells**6
        shell_powers.append(float(numpy.sum(mode_powers)))
        shell_scatters.append(float(numpy.sqrt(2.0 / shell_k_magnitudes.size)))
    return ShellSpectrum(
        power_spectrum=numpy.array(shell_powers),
        relative_scatter=numpy.array(shell_scatters),
    )


##
## === POWER SPECTRUM TEST
##


class TestPowerSpectrum:
    """
    Measure the power spectra of two kinds of field whose spectra are known, one kind in each column of the figure.

    A sum of plane waves has all of its power in the shells of those waves, so its spectrum must match to round-off.
    A random field with a power-law spectrum only follows its law on average, so its spectrum must scatter around the law
    by as much as the number of modes in each shell allows, and no more. Neither comparison has a free amplitude.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_cells: int = 128
        ## the waves point along and across the axes, and are weaker the smaller they are
        self.plane_waves: list[PlaneWave] = [
            PlaneWave(mode_numbers=(2, 1, 0), amplitude=1.0),
            PlaneWave(mode_numbers=(0, 4, 3), amplitude=0.5),
            PlaneWave(mode_numbers=(6, -6, 5), amplitude=0.25),
            PlaneWave(mode_numbers=(12, 9, -12), amplitude=0.125),
        ]
        ## a colour that no power law uses, because the two columns show different fields
        self.wave_color: str = "mediumorchid"
        self.power_laws: list[PowerLaw] = [
            PowerLaw(exponent=-1.0, label=r"$k^{-1}$", color="royalblue"),
            PowerLaw(exponent=-5.0 / 3.0, label=r"$k^{-5/3}$", color="forestgreen"),
            PowerLaw(exponent=-3.0, label=r"$k^{-3}$", color="orangered"),
        ]
        ## pass criteria: the largest error for the waves, relative to their total power, and the
        ## root-mean-square deviation from each law over the expected scatter, which is 1 on average
        self.max_wave_error: float = 1e-12
        self.scatter_ratio_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.7,
            upper=1.3,
        )

    def run(
        self,
    ) -> None:
        ## the generators draw from the shared random state of numpy
        numpy.random.seed(self.seed)
        domain = self._build_domain()
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=2,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        failed_checks: list[str] = []
        waves_passed = self._test_plane_waves(
            field_panel=panel_grid[0, 0],
            spectrum_panel=panel_grid[1, 0],
            domain=domain,
        )
        if not waves_passed:
            failed_checks.append("plane waves")
        for power_law in self.power_laws:
            law_passed = self._test_power_law(
                spectrum_panel=panel_grid[0, 1],
                ratio_panel=panel_grid[1, 1],
                domain=domain,
                power_law=power_law,
            )
            if not law_passed:
                failed_checks.append(power_law.label)
        self._annotate_power_law_panels(
            spectrum_panel=panel_grid[0, 1],
            ratio_panel=panel_grid[1, 1],
        )
        panel_grid[0, 0].set_title("Four plane waves")
        panel_grid[0, 1].set_title("Random fields")
        ## save before asserting, so a fail stays inspectable
        figure_path = Path(__file__).parent / "power_spectrum.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        assert not failed_checks, f"test failed for: {ww_lists.format_list_as_string(elems=failed_checks)}."
        manage_log.log_outcome(
            "Power spectrum: all checks passed.",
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

    def _test_plane_waves(
        self,
        *,
        field_panel: manage_figure.Panel,
        spectrum_panel: manage_figure.Panel,
        domain: domain_models.UniformGridDomain_3D,
    ) -> bool:
        wave_sfield = self._generate_wave_sfield(domain)
        measured_spectrum = compute_spectra.compute_isotropic_power_spectrum_field(wave_sfield)
        expected_power = compute_wave_spectrum(
            plane_waves=self.plane_waves,
            k_bin_centers=measured_spectrum.k_bin_centers_1d,
        )
        power_errors = numpy.abs(measured_spectrum.power_spectrum_1d - expected_power)
        largest_error = float(numpy.max(power_errors) / numpy.sum(expected_power))
        manage_log.log_note(f"plane waves: largest error in any shell = {largest_error:.1e} of the total power")
        self._plot_wave_slice(
            panel=field_panel,
            wave_sfield=wave_sfield,
        )
        self._plot_wave_spectrum(
            panel=spectrum_panel,
            k_bin_centers=measured_spectrum.k_bin_centers_1d,
            measured_power=measured_spectrum.power_spectrum_1d,
            expected_power=expected_power,
        )
        return largest_error < self.max_wave_error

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
        manage_figure.place_axis_labels(
            panel=panel,
            x_label_side=box_positions.Positions.Side.Top,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=r"slice of the field $f$",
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
        empty_power_label = latex_labels.format_power_of_ten(largest_empty_power, num_significant_digits=1)
        panel.vlines(
            x=k_bin_centers[holds_wave],
            ymin=1e-4,
            ymax=expected_power[holds_wave],
            color="black",
        )
        panel.plot(
            k_bin_centers[holds_wave],
            measured_power[holds_wave],
            marker="o",
            ls="",
            color=self.wave_color,
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.95,
            y_pos_fraction=0.75,
            label=rf"all other $k$: $\sim {empty_power_label.content}$",
            x_alignment=box_positions.Positions.Side.Right,
        )
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=["-", "o"],
            labels=[r"exact spectrum of $f$", "measured"],
            colors=["black", self.wave_color],
        )
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.set_xlim((0.8, 80.0))
        panel.set_ylim((1e-4, 3.0))
        panel.set_xlabel(r"$k$")
        panel.set_ylabel(r"$E(k)$")

    def _test_power_law(
        self,
        *,
        spectrum_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
        domain: domain_models.UniformGridDomain_3D,
        power_law: PowerLaw,
    ) -> bool:
        random_sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=domain.resolution,
            spectrum_exponent=power_law.exponent,
        )
        random_sfield = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=random_sarray_3d,
            uniform_grid_domain_3d=domain,
            field_name="random",
            latex_label=r"f",
        )
        measured_spectrum = compute_spectra.compute_isotropic_power_spectrum_field(random_sfield)
        ## the grid holds only part of the last shell, at k = N/2
        k_bin_centers = measured_spectrum.k_bin_centers_1d[:-1]
        measured_power = measured_spectrum.power_spectrum_1d[:-1]
        expected_spectrum = compute_powerlaw_spectrum(
            exponent=power_law.exponent,
            k_bin_centers=k_bin_centers,
            num_cells=self.num_cells,
        )
        power_ratios = measured_power / expected_spectrum.power_spectrum
        scaled_deviations = (power_ratios - 1.0) / expected_spectrum.relative_scatter
        scatter_ratio = float(numpy.sqrt(numpy.mean(scaled_deviations**2)))
        manage_log.log_note(f"{power_law.label}: scatter around the law = {scatter_ratio:.2f} of the expected scatter")
        self._plot_power_law(
            spectrum_panel=spectrum_panel,
            ratio_panel=ratio_panel,
            power_law=power_law,
            k_bin_centers=k_bin_centers,
            measured_power=measured_power,
            power_ratios=power_ratios,
            relative_scatter=expected_spectrum.relative_scatter,
        )
        return self.scatter_ratio_bounds.lower < scatter_ratio < self.scatter_ratio_bounds.upper

    def _plot_power_law(
        self,
        *,
        spectrum_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
        power_law: PowerLaw,
        k_bin_centers: NDArray[Any],
        measured_power: NDArray[Any],
        power_ratios: NDArray[Any],
        relative_scatter: NDArray[Any],
    ) -> None:
        """
        The smooth law is `4 pi k^exponent / N^6`; the ratio is to the power of the modes in each shell instead.

        The two differ at small `k`, where a shell holds too few modes to fill it evenly.
        """
        smooth_law = 4.0 * numpy.pi * k_bin_centers**power_law.exponent / self.num_cells**6
        spectrum_panel.plot(
            k_bin_centers,
            measured_power * self.num_cells**6,
            marker="o",
            ms=3.0,
            ls="",
            color=power_law.color,
        )
        annotate_panel.overlay_curve(
            panel=spectrum_panel,
            x_values=k_bin_centers,
            y_values=smooth_law * self.num_cells**6,
            color="black",
            linestyle="--",
            zorder=3.0,
        )
        ratio_panel.plot(
            k_bin_centers,
            power_ratios,
            marker="o",
            ms=3.0,
            ls="",
            color=power_law.color,
        )
        ## the band is the same for every law, so draw it once
        if power_law is self.power_laws[0]:
            ratio_panel.fill_between(
                x=k_bin_centers,
                y1=1.0 - relative_scatter,
                y2=1.0 + relative_scatter,
                color="black",
                alpha=0.15,
                linewidth=0.0,
            )

    def _annotate_power_law_panels(
        self,
        *,
        spectrum_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
    ) -> None:
        for panel in (spectrum_panel, ratio_panel):
            panel.set_xscale("log")
            panel.set_xlim((0.8, 80.0))
            panel.set_xlabel(r"$k$")
            manage_figure.place_axis_labels(
                panel=panel,
                y_label_side=box_positions.Positions.Side.Right,
            )
        manage_figure.place_axis_labels(
            panel=spectrum_panel,
            x_label_side=box_positions.Positions.Side.Top,
        )
        spectrum_panel.set_yscale("log")
        spectrum_panel.set_ylabel(r"$N^6 E(k)$")
        ratio_panel.axhline(
            y=1.0,
            color="black",
            ls="--",
        )
        ratio_panel.set_ylim((0.0, 2.0))
        ratio_panel.set_ylabel(r"measured / expected")
        annotate_panel.add_custom_legend(
            panel=spectrum_panel,
            artists=["--", *(["o"] * len(self.power_laws))],
            labels=["exact law", *[_power_law.label for _power_law in self.power_laws]],
            colors=["black", *[_power_law.color for _power_law in self.power_laws]],
            anchor_point_fraction=(0.0, 0.0),
            anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
        )
        annotate_panel.add_text(
            panel=ratio_panel,
            x_pos_fraction=0.95,
            y_pos_fraction=0.05,
            label=r"band: expected scatter, $1\sigma$",
            x_alignment=box_positions.Positions.Side.Right,
            y_alignment=box_positions.Positions.Side.Bottom,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestPowerSpectrum()
    test.run()

## } V-TEST
