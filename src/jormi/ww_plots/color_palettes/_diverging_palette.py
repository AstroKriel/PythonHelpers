## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

from dataclasses import dataclass

## third-party
import matplotlib.colors as mpl_colors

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
from jormi.ww_validation import validate_types

##
## === DIVERGING PALETTE
##


@dataclass(
    frozen=True,
    kw_only=True,
)
class DivergingPalette(ColorPalette):
    """
    A continuous, two-sided color palette anchored at a midpoint.

    Use `from_name` or `from_colors` to construct.
    """

    value_bounds: bounds_types.IncreasingBounds  # data values at the two ends of the palette
    mid_value: float  # midpoint; must lie strictly inside `value_bounds`
    palette_bounds: bounds_types.IncreasingBounds = FULL_PALETTE_BOUNDS  # portion of palette to use, in [0, 1]

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_type(
            param=self.value_bounds,
            valid_types=bounds_types.IncreasingBounds,
            param_name="value_bounds",
        )
        validate_types.ensure_finite_float(
            param=self.mid_value,
            param_name="mid_value",
        )
        if not (self.value_bounds.lower < self.mid_value < self.value_bounds.upper):
            raise ValueError(
                f"`mid_value` must lie strictly inside `value_bounds`; got `mid_value={self.mid_value}`"
                f" and `value_bounds={self.value_bounds}`.",
            )
        ensure_palette_bounds_in_unit_interval(self.palette_bounds)

    @classmethod
    def from_name(
        cls,
        *,
        value_bounds: bounds_types.IncreasingBounds,
        mid_value: float,
        palette_name: str = "blue-white-red",
        palette_bounds: bounds_types.IncreasingBounds = FULL_PALETTE_BOUNDS,
    ) -> "DivergingPalette":
        return cls(
            value_bounds=value_bounds,
            mid_value=mid_value,
            palette_bounds=palette_bounds,
            _base_cmap=resolve_palette_cmap(palette_name),
        )

    @classmethod
    def from_colors(
        cls,
        *,
        value_bounds: bounds_types.IncreasingBounds,
        mid_value: float,
        colors: list[str],
        palette_bounds: bounds_types.IncreasingBounds = FULL_PALETTE_BOUNDS,
    ) -> "DivergingPalette":
        ## look-up table size should be 256 to match 8-bit color depth (this exceeds perceptual resolution)
        cmap = mpl_colors.LinearSegmentedColormap.from_list(
            name="custom-diverging-cmap",
            colors=colors,
            N=256,
        )
        return cls(
            value_bounds=value_bounds,
            mid_value=mid_value,
            palette_bounds=palette_bounds,
            _base_cmap=cmap,
        )

    @property
    def mpl_norm(
        self,
    ) -> mpl_colors.TwoSlopeNorm:
        return mpl_colors.TwoSlopeNorm(
            vmin=self.value_bounds.lower,
            vcenter=self.mid_value,
            vmax=self.value_bounds.upper,
        )

    @property
    def mpl_cmap(
        self,
    ) -> mpl_colors.Colormap:
        return subset_palette(
            palette_cmap=self._base_cmap,
            palette_bounds=self.palette_bounds,
            palette_label="subset-diverging-cmap",
        )

    def with_value_bounds(
        self,
        value_bounds: bounds_types.IncreasingBounds,
    ) -> "DivergingPalette":
        return dataclasses.replace(
            self,
            value_bounds=value_bounds,
        )

    def with_mid_value(
        self,
        mid_value: float,
    ) -> "DivergingPalette":
        return dataclasses.replace(self, mid_value=mid_value)


## } MODULE
