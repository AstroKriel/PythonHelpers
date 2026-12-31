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
class PowerLawScaling:
    exponent: float
    label: str
    color: str


@dataclass(frozen=True)
class ShellSpectrum:
    """Expected power in each shell, and how far one random field is expected to scatter from it, relative to that power."""

    power_spectrum: NDArray[Any]
    relative_scatter: NDArray[Any]


##
## === EXPECTED SPECTRUM
##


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
## === POWER-LAW SPECTRUM TEST
##


class TestPowerLawSpectrum:
    """
    Measure the power spectra of random fields that were made with a power-law scaling.

    A random field only follows its scaling on average, so its spectrum must scatter around the scaling by as much as the number
    of modes in each shell allows, and no more. The comparison has no free amplitude.
    """

    def __init__(
        self,
    ):
        ## sample parameters
        self.seed: int = 42
        self.num_cells: int = 128
        self.scalings: list[PowerLawScaling] = [
            PowerLawScaling(
                exponent=-1.0,
                label=r"$k^{-1}$",
                color="royalblue",
            ),
            PowerLawScaling(
                exponent=-5.0 / 3.0,
                label=r"$k^{-5/3}$",
                color="forestgreen",
            ),
            PowerLawScaling(
                exponent=-3.0,
                label=r"$k^{-3}$",
                color="orangered",
            ),
        ]
        ## pass criterion: the root-mean-square deviation from each scaling over the expected scatter, which is 1 on average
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
        spectrum_panel = panel_grid[1, 0]
        ratio_panel = panel_grid[1, 1]
        failed_scalings: list[str] = []
        for scaling in self.scalings:
            random_sfield = self._generate_random_sfield(
                domain=domain,
                scaling=scaling,
            )
            ## draw the fields with the shallowest and the steepest scaling, which look the most different
            if scaling is self.scalings[0]:
                self._plot_field_slice(
                    panel=panel_grid[0, 0],
                    random_sfield=random_sfield,
                    scaling=scaling,
                )
            elif scaling is self.scalings[-1]:
                self._plot_field_slice(
                    panel=panel_grid[0, 1],
                    random_sfield=random_sfield,
                    scaling=scaling,
                )
            scaling_passed = self._test_scaling(
                spectrum_panel=spectrum_panel,
                ratio_panel=ratio_panel,
                random_sfield=random_sfield,
                scaling=scaling,
            )
            if not scaling_passed:
                failed_scalings.append(scaling.label)
        self._annotate_spectrum_panels(
            spectrum_panel=spectrum_panel,
            ratio_panel=ratio_panel,
        )
        ## save before asserting, so a fail stays inspectable
        figure_path = Path(__file__).parent / "powerlaw_spectrum.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
        )
        assert not failed_scalings, f"test failed for: {ww_lists.format_list_as_string(elems=failed_scalings)}."
        manage_log.log_outcome(
            "Power-law spectrum: all checks passed.",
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

    def _generate_random_sfield(
        self,
        *,
        domain: domain_models.UniformGridDomain_3D,
        scaling: PowerLawScaling,
    ) -> field_models.ScalarField_3D:
        random_sarray_3d = generate_farrays.generate_powerlaw_random_3d_sarray(
            resolution=domain.resolution,
            spectrum_exponent=scaling.exponent,
        )
        return field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=random_sarray_3d,
            uniform_grid_domain_3d=domain,
            field_name="random",
            latex_label=r"f",
        )

    def _plot_field_slice(
        self,
        *,
        panel: manage_figure.Panel,
        random_sfield: field_models.ScalarField_3D,
        scaling: PowerLawScaling,
    ) -> None:
        random_slice = slice_fields.slice_3d_sfield(
            random_sfield,
            out_of_plane_axis=2,
            slice_index=0,
        )
        plot_fields.plot_2d_sfield(
            random_slice,
            panel=panel,
            palette_config=add_color.SequentialPaletteConfig(palette_name="cmr.arctic"),
            add_colorbar=False,
            label_axes=False,
        )
        panel.set_xticks([])
        panel.set_yticks([])
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=f"random field with $E(k) \\sim$ {scaling.label}",
            y_alignment=box_positions.Positions.Side.Top,
            box_alpha=0.8,
        )

    def _test_scaling(
        self,
        *,
        spectrum_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
        random_sfield: field_models.ScalarField_3D,
        scaling: PowerLawScaling,
    ) -> bool:
        measured_spectrum = compute_spectra.compute_isotropic_power_spectrum_field(random_sfield)
        ## the grid holds only part of the last shell, at k = N/2
        k_bin_centers = measured_spectrum.k_bin_centers_1d[:-1]
        measured_power = measured_spectrum.power_spectrum_1d[:-1]
        expected_spectrum = compute_powerlaw_spectrum(
            exponent=scaling.exponent,
            k_bin_centers=k_bin_centers,
            num_cells=self.num_cells,
        )
        power_ratios = measured_power / expected_spectrum.power_spectrum
        scaled_deviations = (power_ratios - 1.0) / expected_spectrum.relative_scatter
        scatter_ratio = float(numpy.sqrt(numpy.mean(scaled_deviations**2)))
        manage_log.log_note(
            f"{scaling.label}: scatter around the scaling = {scatter_ratio:.2f} of the expected scatter",
        )
        self._plot_scaling(
            spectrum_panel=spectrum_panel,
            ratio_panel=ratio_panel,
            scaling=scaling,
            k_bin_centers=k_bin_centers,
            measured_power=measured_power,
            expected_total_power=float(numpy.sum(expected_spectrum.power_spectrum)),
            power_ratios=power_ratios,
            relative_scatter=expected_spectrum.relative_scatter,
        )
        return self.scatter_ratio_bounds.lower < scatter_ratio < self.scatter_ratio_bounds.upper

    def _plot_scaling(
        self,
        *,
        spectrum_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
        scaling: PowerLawScaling,
        k_bin_centers: NDArray[Any],
        measured_power: NDArray[Any],
        expected_total_power: float,
        power_ratios: NDArray[Any],
        relative_scatter: NDArray[Any],
    ) -> None:
        """
        The smooth scaling is `4 pi k^exponent / N^6`; the ratio is to the power of the modes in each shell instead.

        Both the measured power and the smooth scaling are drawn as a fraction of the same expected total power. The smooth
        scaling and the power of the modes differ at small `k`, where a shell holds too few modes to fill it evenly.
        """
        smooth_scaling = 4.0 * numpy.pi * k_bin_centers**scaling.exponent / self.num_cells**6
        log10_k_values = numpy.log10(k_bin_centers)
        spectrum_panel.plot(
            log10_k_values,
            numpy.log10(measured_power / expected_total_power),
            marker="o",
            ms=3.0,
            ls="",
            color=scaling.color,
        )
        annotate_panel.overlay_curve(
            panel=spectrum_panel,
            x_values=log10_k_values,
            y_values=numpy.log10(smooth_scaling / expected_total_power),
            color="black",
            linestyle="--",
            zorder=3.0,
        )
        ratio_panel.plot(
            log10_k_values,
            power_ratios,
            marker="o",
            ms=3.0,
            ls="",
            color=scaling.color,
        )
        ## the band is the same for every scaling, so draw it once
        if scaling is self.scalings[0]:
            ratio_panel.fill_between(
                x=log10_k_values,
                y1=1.0 - relative_scatter,
                y2=1.0 + relative_scatter,
                color="black",
                alpha=0.15,
                linewidth=0.0,
            )

    def _annotate_spectrum_panels(
        self,
        *,
        spectrum_panel: manage_figure.Panel,
        ratio_panel: manage_figure.Panel,
    ) -> None:
        for panel in (spectrum_panel, ratio_panel):
            panel.set_xlim((-0.1, 1.9))
            panel.set_xlabel(r"$\log_{10}(k)$")
        spectrum_panel.set_ylim((-5.6, 0.4))
        spectrum_panel.set_ylabel(r"$\log_{10}(E / E_\mathrm{tot})$")
        ratio_panel.axhline(
            y=1.0,
            color="black",
            ls="--",
        )
        ratio_panel.set_ylim((0.0, 2.0))
        ratio_panel.set_ylabel(r"measured / expected")
        manage_figure.place_axis_labels(
            panel=ratio_panel,
            y_label_side=box_positions.Positions.Side.Right,
        )
        annotate_panel.add_custom_legend(
            panel=spectrum_panel,
            artists=["--", *(["o"] * len(self.scalings))],
            labels=["expected scaling", *[_scaling.label for _scaling in self.scalings]],
            colors=["black", *[_scaling.color for _scaling in self.scalings]],
            anchor_point_fraction=(0.0, 0.0),
            anchor_at_corner=box_positions.Positions.Corner.BottomLeft,
        )
        annotate_panel.add_text(
            panel=ratio_panel,
            x_pos_fraction=0.95,
            y_pos_fraction=0.05,
            label=r"band: $1\sigma$ expected scatter",
            x_alignment=box_positions.Positions.Side.Right,
            y_alignment=box_positions.Positions.Side.Bottom,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestPowerLawSpectrum()
    test.run()

## } V-TEST
