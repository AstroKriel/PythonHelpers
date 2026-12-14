## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

from dataclasses import dataclass

## third-party
import matplotlib.colors as mpl_colors
import numpy

## local
## import directly from the module file (not via the package __init__) to avoid a static import cycle
from jormi.ww_plots.color_palettes._base_palette import (
    FULL_PALETTE_BOUNDS,
    ColorPalette,
    ensure_palette_bounds_in_unit_interval,
    resolve_palette_cmap,
    subset_palette,
)
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_arrays, validate_types

##
## === DISCRETE PALETTE
##


@dataclass(
    frozen=True,
    kw_only=True,
)
class DiscretePalette(ColorPalette):
    """
    A discrete color palette defined by explicit bin edges.

    Use `from_name`, `from_colors`, or `from_uniform_bins` to construct.
    """

    bin_edges: tuple[float, ...]  # strictly increasing bin edges; N edges define N-1 bins
    palette_bounds: bounds_types.IncreasingBounds = FULL_PALETTE_BOUNDS  # portion of palette to use, in [0, 1]

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_tuple_of_numbers(
            param=self.bin_edges,
            param_name="bin_edges",
        )
        if len(self.bin_edges) < 2:
            raise ValueError("`bin_edges` must have at least 2 elements.")
        validate_arrays.ensure_strictly_increasing_array(
            array=numpy.asarray(self.bin_edges, dtype=numpy.float64),
            param_name="bin_edges",
        )
        ensure_palette_bounds_in_unit_interval(self.palette_bounds)

    @classmethod
    def from_name(
        cls,
        *,
        bin_edges: tuple[float, ...],
        palette_name: str = "cmr.arctic",
        palette_bounds: bounds_types.IncreasingBounds = FULL_PALETTE_BOUNDS,
    ) -> "DiscretePalette":
        return cls(
            bin_edges=bin_edges,
            palette_bounds=palette_bounds,
            _base_cmap=resolve_palette_cmap(palette_name),
        )

    @classmethod
    def from_colors(
        cls,
        *,
        bin_edges: tuple[float, ...],
        colors: list[str],
        palette_bounds: bounds_types.IncreasingBounds = FULL_PALETTE_BOUNDS,
    ) -> "DiscretePalette":
        ## look-up table size should be 256 to match 8-bit color depth (this exceeds perceptual resolution)
        cmap = mpl_colors.LinearSegmentedColormap.from_list(
            name="custom-discrete-cmap",
            colors=colors,
            N=256,
        )
        return cls(
            bin_edges=bin_edges,
            palette_bounds=palette_bounds,
            _base_cmap=cmap,
        )

    @classmethod
    def from_uniform_bins(
        cls,
        *,
        value_bounds: bounds_types.StrictlyIncreasingBounds,
        num_bins: int,
        palette_name: str = "cmr.arctic",
        palette_bounds: bounds_types.IncreasingBounds = FULL_PALETTE_BOUNDS,
    ) -> "DiscretePalette":
        """Construct with evenly spaced bin_edges across value_bounds."""
        validate_types.ensure_type(
            param=value_bounds,
            valid_types=bounds_types.StrictlyIncreasingBounds,
            param_name="value_bounds",
        )
        bin_edges = tuple(
            float(value) for value in numpy.linspace(
                start=value_bounds.lower,
                stop=value_bounds.upper,
                num=num_bins + 1,
            )
        )
        return cls.from_name(
            bin_edges=bin_edges,
            palette_name=palette_name,
            palette_bounds=palette_bounds,
        )

    @property
    def value_bounds(
        self,
    ) -> bounds_types.StrictlyIncreasingBounds:
        return bounds_types.StrictlyIncreasingBounds(
            lower=self.bin_edges[0],
            upper=self.bin_edges[-1],
        )

    @property
    def mpl_norm(
        self,
    ) -> mpl_colors.BoundaryNorm:
        num_bins = len(self.bin_edges) - 1
        return mpl_colors.BoundaryNorm(
            boundaries=list(self.bin_edges),
            ncolors=num_bins,
        )

    @property
    def mpl_cmap(
        self,
    ) -> mpl_colors.ListedColormap:
        num_bins = len(self.bin_edges) - 1
        continuous_cmap = subset_palette(
            palette_cmap=self._base_cmap,
            palette_bounds=self.palette_bounds,
            palette_label="subset-discrete-cmap",
        )
        sampled_colors = continuous_cmap(
            numpy.linspace(
                start=0.0,
                stop=1.0,
                num=num_bins,
            ),
        )
        return mpl_colors.ListedColormap(sampled_colors)

    def with_bin_edges(
        self,
        bin_edges: tuple[float, ...],
    ) -> "DiscretePalette":
        return dataclasses.replace(self, bin_edges=bin_edges)


## } MODULE
