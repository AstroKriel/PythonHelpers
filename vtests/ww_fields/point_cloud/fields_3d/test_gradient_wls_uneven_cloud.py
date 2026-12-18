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
from huginn import manage_log

## local
from jormi.ww_arrays import compute_norms
from jormi.ww_arrays.farray_algebra import tensor_operators
from jormi.ww_data import fit_series, series_types
from jormi.ww_fields.point_cloud.fields_3d import (
    domain_models,
    field_models,
    field_operators,
)
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    latex_labels,
    manage_figure,
    style_figure,
)
from jormi.ww_types import bounds_types, box_positions

##
## === DATA TYPES
##


@dataclass(frozen=True)
class UnevenProfile:
    """A centrally concentrated cloud: its number density falls as `r^(-density_slope)` beyond the core."""

    label: str
    density_slope: float
    scored_half_width: float
    color: str
    marker: str
    is_checked: bool


@dataclass(frozen=True)
class MeasuredCloud:
    """One cloud: the local resolution, the stencil skew and the gradient error at each of its points, and which points are scored."""

    log10_resolution_sfield: field_models.ScalarField_PointCloud
    stencil_skew_sfield: field_models.ScalarField_PointCloud
    grad_f_error_magnitude_sfield: field_models.ScalarField_PointCloud
    is_scored: NDArray[numpy.bool_]

    @property
    def num_points(
        self,
    ) -> int:
        return self.log10_resolution_sfield.domain.num_cells

    @property
    def scored_log10_resolutions(
        self,
    ) -> NDArray[Any]:
        log10_resolution_sarray = field_models.extract_pointcloud_sarray(self.log10_resolution_sfield)
        return log10_resolution_sarray[self.is_scored]

    @property
    def scored_stencil_skews(
        self,
    ) -> NDArray[Any]:
        stencil_skew_sarray = field_models.extract_pointcloud_sarray(self.stencil_skew_sfield)
        return stencil_skew_sarray[self.is_scored]

    @property
    def scored_grad_f_error_magnitudes(
        self,
    ) -> NDArray[Any]:
        grad_f_error_magnitude_sarray = field_models.extract_pointcloud_sarray(self.grad_f_error_magnitude_sfield)
        return grad_f_error_magnitude_sarray[self.is_scored]

    @property
    def scored_grad_f_errors_per_spacing(
        self,
    ) -> NDArray[Any]:
        """The error divided by the local spacing `n^(-1/3)`, which removes the first-order shrinking with resolution."""
        local_spacings = 10.0**(-self.scored_log10_resolutions)
        return self.scored_grad_f_error_magnitudes / local_spacings


@dataclass(frozen=True)
class MeasuredProfile:
    """An uneven cloud measured: its binned error against resolution, the fitted slope, and its error over each even cloud."""

    uneven_profile: UnevenProfile
    measured_cloud: MeasuredCloud
    binned_errors: series_types.GaussianSeries
    fit_summary: fit_series.LinearFitSummary
    error_ratios: list[float]


@dataclass(frozen=True)
class EvenReference:
    """An evenly distributed cloud reduced to one point: its resolution `log10((N / V)^(1/3))` and its error over the scored cube."""

    log10_resolution: float
    log10_rms_error: float


##
## === HELPER FUNCTIONS
##


def sample_uneven_positions(
    *,
    random_generator: numpy.random.Generator,
    num_points: int,
    core_radius: float,
    outer_radius: float,
    density_slope: float,
) -> NDArray[Any]:
    """Positions in a sphere with number density `(1 + (r / core_radius)^2)^(-density_slope / 2)`; shape (3, num_points)."""
    radius_grid = numpy.linspace(
        start=0.0,
        stop=outer_radius,
        num=10_000,
    )
    number_density = (1.0 + (radius_grid / core_radius)**2)**(-0.5 * density_slope)
    shell_counts = radius_grid**2 * number_density
    cumulative_counts = numpy.cumsum(shell_counts)
    cumulative_fraction = cumulative_counts / cumulative_counts[-1]
    uniform_draws = random_generator.uniform(
        low=0.0,
        high=1.0,
        size=num_points,
    )
    radii = numpy.interp(
        x=uniform_draws,
        xp=cumulative_fraction,
        fp=radius_grid,
    )
    directions = random_generator.normal(size=(3, num_points))
    direction_lengths = numpy.linalg.norm(
        directions,
        axis=0,
    )
    unit_directions = directions / direction_lengths[numpy.newaxis, :]
    return radii[numpy.newaxis, :] * unit_directions


def make_open_domain(
    *,
    positions: NDArray[Any],
    half_width: float,
) -> domain_models.PointCloudDomain_3D:
    """A non-periodic domain over the cube `|x_i| < half_width`."""
    axis_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=-half_width,
        upper=half_width,
    )
    return domain_models.PointCloudDomain_3D(
        periodicity=(False, False, False),
        domain_bounds=(axis_bounds, axis_bounds, axis_bounds),
        positions=positions,
    )


def generate_quadratic_vfield(
    point_cloud_domain_3d: domain_models.PointCloudDomain_3D,
) -> field_models.VectorField_PointCloud:
    """
    `f = (x_1^2 / 2 + x_0^2 / 4, x_2^2 / 2 + x_1^2 / 4, x_0^2 / 2 + x_2^2 / 4)` at the positions of the domain;
    its second derivatives are the same everywhere, so the error depends on the local spacing and not on where the point sits.
    """
    x0_positions, x1_positions, x2_positions = point_cloud_domain_3d.positions
    f_varray = numpy.stack(
        [
            0.5 * x1_positions**2 + 0.25 * x0_positions**2,
            0.5 * x2_positions**2 + 0.25 * x1_positions**2,
            0.5 * x0_positions**2 + 0.25 * x2_positions**2,
        ],
    )
    return field_models.VectorField_PointCloud.from_pointcloud_varray(
        varray_pointcloud=f_varray,
        point_cloud_domain=point_cloud_domain_3d,
        field_name="f",
        latex_label=r"\vec{f}",
    )


def generate_true_grad_r2tfield(
    point_cloud_domain_3d: domain_models.PointCloudDomain_3D,
) -> field_models.RankTwoTensorField_PointCloud:
    """The gradient `d_i f_j` of `f`, worked out by hand and indexed `[j, i]`, at the positions of the domain."""
    x0_positions, x1_positions, x2_positions = point_cloud_domain_3d.positions
    grad_f_r2tarray = numpy.zeros((3, 3, point_cloud_domain_3d.num_cells))
    grad_f_r2tarray[0, 0] = 0.5 * x0_positions
    grad_f_r2tarray[0, 1] = x1_positions
    grad_f_r2tarray[1, 1] = 0.5 * x1_positions
    grad_f_r2tarray[1, 2] = x2_positions
    grad_f_r2tarray[2, 2] = 0.5 * x2_positions
    grad_f_r2tarray[2, 0] = x0_positions
    return field_models.RankTwoTensorField_PointCloud.from_pointcloud_r2tarray(
        r2tarray_pointcloud=grad_f_r2tarray,
        point_cloud_domain=point_cloud_domain_3d,
        field_name="true_grad_f",
        latex_label=r"\nabla \vec{f}",
    )


def compute_log10_resolution_sfield(
    *,
    point_cloud_domain_3d: domain_models.PointCloudDomain_3D,
    num_neighbors: int,
) -> field_models.ScalarField_PointCloud:
    """`log10(n^(1/3))`, where `n` is the number of points per unit volume in the sphere reaching the `num_neighbors`-th neighbour."""
    neighbor_distances, _ = point_cloud_domain_3d.neighbor_search.query_own_neighbors(num_neighbors=num_neighbors)
    enclosing_radii = neighbor_distances[:, -1]
    local_spacings = enclosing_radii * (4.0 * numpy.pi / (3.0 * num_neighbors))**(1.0 / 3.0)
    log10_resolution_sarray = -numpy.log10(local_spacings)
    return field_models.ScalarField_PointCloud.from_pointcloud_sarray(
        sarray_pointcloud=log10_resolution_sarray,
        point_cloud_domain=point_cloud_domain_3d,
        field_name="log10_resolution",
        latex_label=r"\log_{10}(n^{1/3})",
    )


def compute_stencil_skew_sfield(
    *,
    point_cloud_domain_3d: domain_models.PointCloudDomain_3D,
    k_neighbors: int,
    weight_power: float,
) -> field_models.ScalarField_PointCloud:
    """
    How lopsided the WLS stencil of each point is: `|M^(-1) sum_k w_k dx_k |dx_k|^2| / <|dx_k|>`, with
    `M = sum_k w_k dx_k dx_k` and `w_k = |dx_k|^(-weight_power)` as in the fit.

    For a field with constant second derivatives, the WLS gradient error is `M^(-1) sum_k w_k dx_k (dx_k . H . dx_k) / 2`,
    so this is its geometric factor, in units of the stencil size: zero for a stencil symmetric about its point.
    """
    neighbor_search = point_cloud_domain_3d.neighbor_search
    neighbor_distances, neighbor_indices = neighbor_search.query_own_neighbors(num_neighbors=k_neighbors)
    displacements = neighbor_search.compute_displacements_to_neighbors(neighbor_indices=neighbor_indices)
    weights = 1.0 / neighbor_distances**weight_power
    normal_matrix = numpy.einsum("nk,nki,nkj->nij", weights, displacements, displacements)
    third_moment = numpy.einsum("nk,nki,nk->ni", weights, displacements, neighbor_distances**2)
    skew_vectors = numpy.linalg.solve(normal_matrix, third_moment[..., numpy.newaxis])[..., 0]
    mean_distances = numpy.mean(neighbor_distances, axis=1)
    stencil_skew_sarray = numpy.linalg.norm(skew_vectors, axis=1) / mean_distances
    return field_models.ScalarField_PointCloud.from_pointcloud_sarray(
        sarray_pointcloud=stencil_skew_sarray,
        point_cloud_domain=point_cloud_domain_3d,
        field_name="stencil_skew",
        latex_label=r"s_\mathrm{stencil}",
    )


def bin_log10_rms(
    *,
    magnitudes: NDArray[Any],
    binned_values: NDArray[Any],
    bin_edges: NDArray[Any],
    min_points_per_bin: int,
) -> series_types.GaussianSeries:
    """`log10` of the root-mean-square of `magnitudes`, binned in `binned_values`; bins with too few points are left out."""
    bin_indices = numpy.digitize(
        x=binned_values,
        bins=bin_edges,
    ) - 1
    bin_centres: list[float] = []
    log10_rms_magnitudes: list[float] = []
    for bin_index in range(len(bin_edges) - 1):
        is_in_bin = (bin_indices == bin_index)
        if (numpy.count_nonzero(is_in_bin) < min_points_per_bin):
            continue
        bin_centre = 0.5 * (bin_edges[bin_index] + bin_edges[bin_index + 1])
        rms_magnitude = compute_norms.compute_rms(magnitudes[is_in_bin])
        bin_centres.append(bin_centre)
        log10_rms_magnitudes.append(float(numpy.log10(rms_magnitude)))
    return series_types.GaussianSeries(
        x_values=numpy.array(bin_centres),
        y_values=numpy.array(log10_rms_magnitudes),
    )


def bin_medians(
    *,
    values: NDArray[Any],
    binned_values: NDArray[Any],
    bin_edges: NDArray[Any],
    min_points_per_bin: int,
) -> series_types.GaussianSeries:
    """The median of `values`, binned in `binned_values`; bins with too few points are left out."""
    bin_indices = numpy.digitize(
        x=binned_values,
        bins=bin_edges,
    ) - 1
    bin_centres: list[float] = []
    median_values: list[float] = []
    for bin_index in range(len(bin_edges) - 1):
        is_in_bin = (bin_indices == bin_index)
        if (numpy.count_nonzero(is_in_bin) < min_points_per_bin):
            continue
        bin_centre = 0.5 * (bin_edges[bin_index] + bin_edges[bin_index + 1])
        bin_centres.append(bin_centre)
        median_values.append(float(numpy.median(values[is_in_bin])))
    return series_types.GaussianSeries(
        x_values=numpy.array(bin_centres),
        y_values=numpy.array(median_values),
    )


def look_up_binned_error(
    *,
    binned_errors: series_types.GaussianSeries,
    bin_edges: NDArray[Any],
    log10_resolution: float,
) -> float:
    """The binned error in the bin that `log10_resolution` falls in."""
    is_inside_bins = (bin_edges[0] <= log10_resolution) and (log10_resolution < bin_edges[-1])
    if not is_inside_bins:
        raise ValueError(
            f"log10 resolution {log10_resolution:.2f} lies outside the bin edges"
            f" [{bin_edges[0]:.2f}, {bin_edges[-1]:.2f}].",
        )
    bin_index = int(
        numpy.digitize(
            x=log10_resolution,
            bins=bin_edges,
        ),
    ) - 1
    bin_centre = 0.5 * (bin_edges[bin_index] + bin_edges[bin_index + 1])
    is_matching_bin = numpy.isclose(
        binned_errors.x_values,
        bin_centre,
    )
    if not numpy.any(is_matching_bin):
        raise ValueError(f"an uneven cloud has too few points at log10 resolution {log10_resolution:.2f}.")
    return float(binned_errors.y_values[is_matching_bin][0])


##
## === NUMERICAL TEST
##


class TestGradientWLSUnevenCloud:
    """
    Codes like Arepo hand over clouds whose point spacing varies by orders of magnitude,
    so the `k` nearest neighbours of a point lean towards the denser side. This test asks
    whether that costs accuracy: at the same local resolution, is the gradient estimated
    on an unevenly distributed cloud, densest at its centre, as accurate as on an even one?
    Each cloud is padded beyond the cube it is scored in, so no scored point sits at an outer edge.

    Two profiles are measured. The pass criteria apply to the shallow one. The steep one shows
    where the criteria stop holding, and the stencil skew `s_stencil` shows why: the error per
    spacing follows the skew of each stencil alone, whatever cloud it sits in.

    `s_stencil` measures how lopsided the neighbours of a point are (see `compute_stencil_skew_sfield`):
    zero when they sit symmetrically around it, larger the more they bunch to one side.
    An even random cloud has a median near 0.65.
    """

    def __init__(
        self,
    ):
        self.seed: int = 42
        self.k_neighbors: int = 20
        self.weight_power: float = 2.0
        ## uneven clouds: padded out to `outer_radius`, each scored in the cube `|x_i| < scored_half_width`
        self.num_points: int = 200_000
        self.core_radius: float = 0.5
        self.outer_radius: float = 8.0
        self.uneven_profiles: list[UnevenProfile] = [
            UnevenProfile(
                label=r"uneven, $n \propto r^{-3}$",
                density_slope=3.0,
                scored_half_width=3.5,
                ## the middle of `cmr.arctic`, the palette of the cloud panel
                color="#3176c6",
                marker="s",
                is_checked=True,
            ),
            UnevenProfile(
                label=r"uneven, $n \propto r^{-6}$",
                density_slope=6.0,
                scored_half_width=1.6,
                color="mediumseagreen",
                marker="D",
                is_checked=False,
            ),
        ]
        ## even reference clouds: filling `|x_i| < even_half_width`, scored in `|x_i| < even_scored_half_width`
        ## doubling `N` steps the resolution by `log10(2) / 3`, about 0.1, across the range the uneven clouds cover
        self.even_num_points_to_test: list[int] = [
            625,
            1_250,
            2_500,
            5_000,
            10_000,
            20_000,
            40_000,
            80_000,
            160_000,
        ]
        self.even_half_width: float = 1.0
        self.even_scored_half_width: float = 0.6
        self.even_label: str = "even"
        self.even_color: str = "orangered"
        self.even_marker: str = "o"
        ## binning in log10 resolution and in stencil skew
        self.resolution_num_neighbors: int = 32
        self.log10_resolution_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.2,
            upper=1.8,
        )
        self.num_resolution_bins: int = 16
        self.stencil_skew_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=1.6,
        )
        self.num_stencil_skew_bins: int = 16
        self.min_points_per_bin: int = 200
        ## data panel: a thin slab through the cloud centre
        self.slab_half_width: float = 0.1
        ## pass criteria for each checked profile: the error shrinks at first order as the local
        ## resolution grows, and at the resolution of every even cloud the uneven cloud is within
        ## 15 percent of it
        self.slope_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=-1.2,
            upper=-0.8,
        )
        self.max_error_ratio_to_even: float = 1.15

    def run(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(seed=self.seed)
        resolution_bin_edges = numpy.linspace(
            start=self.log10_resolution_bounds.lower,
            stop=self.log10_resolution_bounds.upper,
            num=self.num_resolution_bins + 1,
        )
        even_volume = (2.0 * self.even_half_width)**3
        even_references: list[EvenReference] = []
        even_clouds: list[MeasuredCloud] = []
        for num_points in self.even_num_points_to_test:
            even_positions = random_generator.uniform(
                low=-self.even_half_width,
                high=self.even_half_width,
                size=(3, num_points),
            )
            even_cloud = self._measure_cloud(
                positions=even_positions,
                padded_half_width=self.even_half_width,
                scored_half_width=self.even_scored_half_width,
            )
            rms_error = compute_norms.compute_rms(even_cloud.scored_grad_f_error_magnitudes)
            even_reference = EvenReference(
                log10_resolution=float(numpy.log10((num_points / even_volume)**(1.0 / 3.0))),
                log10_rms_error=float(numpy.log10(rms_error)),
            )
            even_references.append(even_reference)
            even_clouds.append(even_cloud)
        measured_profiles: list[MeasuredProfile] = []
        for uneven_profile in self.uneven_profiles:
            measured_profile = self._measure_profile(
                random_generator=random_generator,
                uneven_profile=uneven_profile,
                resolution_bin_edges=resolution_bin_edges,
                even_references=even_references,
            )
            measured_profiles.append(measured_profile)
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=2,
            num_panel_cols=2,
            panel_aspect_ratio=1.0,
        )
        self._plot_cloud_slab(
            panel=panel_grid[0, 0],
            measured_profile=measured_profiles[0],
        )
        self._plot_error_scaling(
            panel=panel_grid[0, 1],
            measured_profiles=measured_profiles,
            even_references=even_references,
        )
        self._plot_error_against_stencil_skew(
            panel=panel_grid[1, 0],
            measured_profiles=measured_profiles,
            even_clouds=even_clouds,
        )
        self._plot_stencil_skew_against_resolution(
            panel=panel_grid[1, 1],
            measured_profiles=measured_profiles,
            even_clouds=even_clouds,
            resolution_bin_edges=resolution_bin_edges,
        )
        file_path = Path(__file__).parent / "gradient_wls_uneven_cloud.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=file_path,
        )
        self._check_results(measured_profiles=measured_profiles)

    def _measure_profile(
        self,
        *,
        random_generator: numpy.random.Generator,
        uneven_profile: UnevenProfile,
        resolution_bin_edges: NDArray[Any],
        even_references: list[EvenReference],
    ) -> MeasuredProfile:
        """Sample and measure one uneven cloud, and compare it with each even cloud at the same resolution."""
        uneven_positions = sample_uneven_positions(
            random_generator=random_generator,
            num_points=self.num_points,
            core_radius=self.core_radius,
            outer_radius=self.outer_radius,
            density_slope=uneven_profile.density_slope,
        )
        uneven_cloud = self._measure_cloud(
            positions=uneven_positions,
            padded_half_width=self.outer_radius,
            scored_half_width=uneven_profile.scored_half_width,
        )
        binned_errors = bin_log10_rms(
            magnitudes=uneven_cloud.scored_grad_f_error_magnitudes,
            binned_values=uneven_cloud.scored_log10_resolutions,
            bin_edges=resolution_bin_edges,
            min_points_per_bin=self.min_points_per_bin,
        )
        fit_summary = fit_series.fit_line(binned_errors)
        error_ratios: list[float] = []
        for even_reference in even_references:
            uneven_log10_rms_error = look_up_binned_error(
                binned_errors=binned_errors,
                bin_edges=resolution_bin_edges,
                log10_resolution=even_reference.log10_resolution,
            )
            log10_error_ratio = uneven_log10_rms_error - even_reference.log10_rms_error
            error_ratios.append(float(10**log10_error_ratio))
        return MeasuredProfile(
            uneven_profile=uneven_profile,
            measured_cloud=uneven_cloud,
            binned_errors=binned_errors,
            fit_summary=fit_summary,
            error_ratios=error_ratios,
        )

    def _measure_cloud(
        self,
        *,
        positions: NDArray[Any],
        padded_half_width: float,
        scored_half_width: float,
    ) -> MeasuredCloud:
        """Estimate the gradient at every point, and mark the points inside the scored cube."""
        point_cloud_domain_3d = make_open_domain(
            positions=positions,
            half_width=padded_half_width,
        )
        f_vfield = generate_quadratic_vfield(point_cloud_domain_3d)
        estimated_grad_f_r2tfield = field_operators.compute_vfield_gradient(
            f_vfield,
            field_name="estimated_grad_f",
            latex_label=r"\nabla \vec{f}^*",
            k_neighbors=self.k_neighbors,
            weight_power=self.weight_power,
        )
        true_grad_f_r2tfield = generate_true_grad_r2tfield(point_cloud_domain_3d)
        estimated_grad_f_r2tarray = field_models.extract_pointcloud_r2tarray(estimated_grad_f_r2tfield)
        true_grad_f_r2tarray = field_models.extract_pointcloud_r2tarray(true_grad_f_r2tfield)
        grad_f_error_r2tarray = estimated_grad_f_r2tarray - true_grad_f_r2tarray
        grad_f_error_magnitude_sarray = tensor_operators.compute_r2tarray_magnitude(grad_f_error_r2tarray)
        grad_f_error_magnitude_sfield = field_models.ScalarField_PointCloud.from_pointcloud_sarray(
            sarray_pointcloud=grad_f_error_magnitude_sarray,
            point_cloud_domain=point_cloud_domain_3d,
            field_name="grad_f_error_magnitude",
            latex_label=r"|\nabla \vec{f} - \nabla \vec{f}^*|",
        )
        log10_resolution_sfield = compute_log10_resolution_sfield(
            point_cloud_domain_3d=point_cloud_domain_3d,
            num_neighbors=self.resolution_num_neighbors,
        )
        stencil_skew_sfield = compute_stencil_skew_sfield(
            point_cloud_domain_3d=point_cloud_domain_3d,
            k_neighbors=self.k_neighbors,
            weight_power=self.weight_power,
        )
        is_scored = numpy.all(
            numpy.abs(positions) < scored_half_width,
            axis=0,
        )
        return MeasuredCloud(
            log10_resolution_sfield=log10_resolution_sfield,
            stencil_skew_sfield=stencil_skew_sfield,
            grad_f_error_magnitude_sfield=grad_f_error_magnitude_sfield,
            is_scored=is_scored,
        )

    def _plot_cloud_slab(
        self,
        *,
        panel: manage_figure.Panel,
        measured_profile: MeasuredProfile,
    ) -> None:
        """The scored cube of an uneven cloud, in a thin slab through its centre, coloured by local resolution."""
        uneven_cloud = measured_profile.measured_cloud
        scored_half_width = measured_profile.uneven_profile.scored_half_width
        x0_positions, x1_positions, x2_positions = uneven_cloud.log10_resolution_sfield.domain.positions
        log10_resolution_sarray = field_models.extract_pointcloud_sarray(uneven_cloud.log10_resolution_sfield)
        is_in_slab = (numpy.abs(x2_positions) < self.slab_half_width)
        is_in_view = (numpy.abs(x0_positions) < scored_half_width) & (numpy.abs(x1_positions) < scored_half_width)
        is_shown = is_in_slab & is_in_view
        shown_log10_resolutions = log10_resolution_sarray[is_shown]
        ## colour across the resolutions actually shown, not the wider binning range
        shown_resolution_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=float(numpy.min(shown_log10_resolutions)),
            upper=float(numpy.max(shown_log10_resolutions)),
        )
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(
                palette_name="cmr.arctic",
                palette_bounds=bounds_types.IncreasingBounds(
                    lower=0.2,
                    upper=0.9,
                ),
            ),
            value_bounds=shown_resolution_bounds,
        )
        panel.scatter(
            x=x0_positions[is_shown],
            y=x1_positions[is_shown],
            c=shown_log10_resolutions,
            cmap=palette.mpl_cmap,
            norm=palette.mpl_norm,
            s=1.0,
            linewidths=0.0,
        )
        num_points_label = latex_labels.format_power_of_ten(uneven_cloud.num_points)
        slab_label = (
            rf"$\{{(x_0, x_1) : |x_2| < {self.slab_half_width}\}}$, $N = {num_points_label.content}$"
            "\n"
            rf"padded out to $\|(x_0, x_1, x_2)\| = {self.outer_radius:g}$"
        )
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.5,
            y_pos_fraction=0.95,
            label=slab_label,
            x_alignment=box_positions.Positions.Center.Center,
            y_alignment=box_positions.Positions.Side.Top,
            box_alpha=0.7,
        )
        add_color.add_inset_colorbar(
            panel=panel,
            palette=palette,
            label=r"$\log_{10}(n^{1/3})$",
            colorbar_corner=box_positions.Positions.Corner.BottomRight,
            box_alpha=0.7,
        )
        panel.set_xlim((-scored_half_width, scored_half_width))
        panel.set_ylim((-scored_half_width, scored_half_width))
        panel.set_xlabel(r"$x_0$")
        panel.set_ylabel(r"$x_1$")

    def _plot_error_scaling(
        self,
        *,
        panel: manage_figure.Panel,
        measured_profiles: list[MeasuredProfile],
        even_references: list[EvenReference],
    ) -> None:
        """Error against local resolution; where an even cloud sits, it should match each uneven cloud."""
        for measured_profile in measured_profiles:
            binned_errors = measured_profile.binned_errors
            panel.scatter(
                x=binned_errors.x_values,
                y=binned_errors.y_values,
                c=[measured_profile.uneven_profile.color],
                marker=measured_profile.uneven_profile.marker,
                edgecolors="black",
                zorder=3,
            )
        panel.scatter(
            x=[_even_reference.log10_resolution for _even_reference in even_references],
            y=[_even_reference.log10_rms_error for _even_reference in even_references],
            c=[self.even_color],
            marker=self.even_marker,
            edgecolors="black",
            zorder=4,
        )
        panel.set_xlabel(r"$\log_{10}(n^{1/3})$")
        panel.set_ylabel(r"$\log_{10}\big(\langle |\nabla \vec{f} - \nabla \vec{f}^*|^2 \rangle^{1/2}\big)$")
        manage_figure.place_axis_labels(
            panel=panel,
            y_label_side=box_positions.Positions.Side.Right,
        )
        self._add_cloud_legend(
            panel=panel,
            measured_profiles=measured_profiles,
        )

    def _plot_error_against_stencil_skew(
        self,
        *,
        panel: manage_figure.Panel,
        measured_profiles: list[MeasuredProfile],
        even_clouds: list[MeasuredCloud],
    ) -> None:
        """Error per spacing against stencil skew; one curve for every cloud means the skew alone sets the error."""
        stencil_skew_bin_edges = numpy.linspace(
            start=self.stencil_skew_bounds.lower,
            stop=self.stencil_skew_bounds.upper,
            num=self.num_stencil_skew_bins + 1,
        )
        even_binned_errors = bin_log10_rms(
            magnitudes=numpy.concatenate([_even_cloud.scored_grad_f_errors_per_spacing for _even_cloud in even_clouds]),
            binned_values=numpy.concatenate([_even_cloud.scored_stencil_skews for _even_cloud in even_clouds]),
            bin_edges=stencil_skew_bin_edges,
            min_points_per_bin=self.min_points_per_bin,
        )
        panel.scatter(
            x=even_binned_errors.x_values,
            y=even_binned_errors.y_values,
            c=[self.even_color],
            marker=self.even_marker,
            edgecolors="black",
            zorder=4,
        )
        for measured_profile in measured_profiles:
            uneven_cloud = measured_profile.measured_cloud
            binned_errors = bin_log10_rms(
                magnitudes=uneven_cloud.scored_grad_f_errors_per_spacing,
                binned_values=uneven_cloud.scored_stencil_skews,
                bin_edges=stencil_skew_bin_edges,
                min_points_per_bin=self.min_points_per_bin,
            )
            panel.scatter(
                x=binned_errors.x_values,
                y=binned_errors.y_values,
                c=[measured_profile.uneven_profile.color],
                marker=measured_profile.uneven_profile.marker,
                edgecolors="black",
                zorder=3,
            )
        panel.set_xlabel(r"$s_\mathrm{stencil}$")
        panel.set_ylabel(r"$\log_{10}\big(\langle (|\nabla \vec{f} - \nabla \vec{f}^*| \, n^{1/3})^2 \rangle^{1/2}\big)$")

    def _plot_stencil_skew_against_resolution(
        self,
        *,
        panel: manage_figure.Panel,
        measured_profiles: list[MeasuredProfile],
        even_clouds: list[MeasuredCloud],
        resolution_bin_edges: NDArray[Any],
    ) -> None:
        """Median stencil skew against local resolution: where the steep cloud is coarse, its stencils skew more."""
        even_median_skews = bin_medians(
            values=numpy.concatenate([_even_cloud.scored_stencil_skews for _even_cloud in even_clouds]),
            binned_values=numpy.concatenate([_even_cloud.scored_log10_resolutions for _even_cloud in even_clouds]),
            bin_edges=resolution_bin_edges,
            min_points_per_bin=self.min_points_per_bin,
        )
        panel.scatter(
            x=even_median_skews.x_values,
            y=even_median_skews.y_values,
            c=[self.even_color],
            marker=self.even_marker,
            edgecolors="black",
            zorder=4,
        )
        for measured_profile in measured_profiles:
            uneven_cloud = measured_profile.measured_cloud
            median_skews = bin_medians(
                values=uneven_cloud.scored_stencil_skews,
                binned_values=uneven_cloud.scored_log10_resolutions,
                bin_edges=resolution_bin_edges,
                min_points_per_bin=self.min_points_per_bin,
            )
            panel.scatter(
                x=median_skews.x_values,
                y=median_skews.y_values,
                c=[measured_profile.uneven_profile.color],
                marker=measured_profile.uneven_profile.marker,
                edgecolors="black",
                zorder=3,
            )
        panel.set_xlabel(r"$\log_{10}(n^{1/3})$")
        panel.set_ylabel(r"$\mathrm{median}(s_\mathrm{stencil})$")
        manage_figure.place_axis_labels(
            panel=panel,
            y_label_side=box_positions.Positions.Side.Right,
        )

    def _add_cloud_legend(
        self,
        *,
        panel: manage_figure.Panel,
        measured_profiles: list[MeasuredProfile],
    ) -> None:
        labels = [_measured_profile.uneven_profile.label for _measured_profile in measured_profiles]
        colors: list[annotate_panel.ColorType] = [_measured_profile.uneven_profile.color for _measured_profile in measured_profiles]
        markers: list[str | None] = [_measured_profile.uneven_profile.marker for _measured_profile in measured_profiles]
        labels.append(self.even_label)
        colors.append(self.even_color)
        markers.append(self.even_marker)
        annotate_panel.add_custom_legend(
            panel=panel,
            artists=markers,
            labels=labels,
            colors=colors,
            anchor_point_fraction=(1.0, 1.0),
            anchor_at_corner=box_positions.Positions.Corner.TopRight,
        )

    def _check_results(
        self,
        *,
        measured_profiles: list[MeasuredProfile],
    ) -> None:
        summary_items: dict[str, str] = {}
        for measured_profile in measured_profiles:
            uneven_profile = measured_profile.uneven_profile
            fitted_slope = measured_profile.fit_summary.slope
            slope_label = f"{fitted_slope.value:.2f} +/- {fitted_slope.sigma:.2f}"
            ratio_label = ", ".join(f"{_error_ratio:.2f}" for _error_ratio in measured_profile.error_ratios)
            median_skew = float(numpy.median(measured_profile.measured_cloud.scored_stencil_skews))
            profile_name = f"density slope {uneven_profile.density_slope:g}"
            summary_items[f"{profile_name}, fitted slope"] = slope_label
            summary_items[f"{profile_name}, uneven over even error"] = ratio_label
            summary_items[f"{profile_name}, median stencil skew"] = f"{median_skew:.2f}"
            if not uneven_profile.is_checked:
                continue
            slope_is_above_lower = (self.slope_bounds.lower < fitted_slope.value)
            slope_is_below_upper = (fitted_slope.value < self.slope_bounds.upper)
            is_converged = slope_is_above_lower and slope_is_below_upper
            assert is_converged, (
                f"gradient error did not shrink at first order on {profile_name}; fitted slope={slope_label}."
            )
            ratios_are_below_threshold = all(
                _error_ratio < self.max_error_ratio_to_even for _error_ratio in measured_profile.error_ratios
            )
            assert ratios_are_below_threshold, (
                f"gradient error on {profile_name} exceeds {self.max_error_ratio_to_even:g} times"
                f" an even cloud at the same resolution; ratios={ratio_label}."
            )
        manage_log.log_outcome(
            "Gradient WLS on uneven clouds: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
            items=summary_items,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestGradientWLSUnevenCloud()
    test.run()

## } V-TEST
