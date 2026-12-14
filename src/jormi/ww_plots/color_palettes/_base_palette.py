## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

from abc import ABC, abstractmethod
from dataclasses import dataclass

## third-party
import matplotlib
import matplotlib.colors as mpl_colors
import numpy

## side-effect import: registers cmasher colormaps with matplotlib
import cmasher  # noqa: F401  # pyright: ignore[reportUnusedImport]

## local
from jormi.ww_plots import annotate_panel
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_types

##
## === CONSTANTS
##

FULL_PALETTE_BOUNDS: bounds_types.IncreasingBounds = bounds_types.IncreasingBounds(
    lower=0.0,
    upper=1.0,
)

##
## === INTERNAL HELPERS
##


def ensure_palette_bounds_in_unit_interval(
    palette_bounds: bounds_types.IncreasingBounds,
) -> None:
    validate_types.ensure_type(
        param=palette_bounds,
        valid_types=bounds_types.IncreasingBounds,
        param_name="palette_bounds",
    )
    validate_types.ensure_in_bounds(
        param=palette_bounds.lower,
        param_name="palette_bounds.lower",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    validate_types.ensure_in_bounds(
        param=palette_bounds.upper,
        param_name="palette_bounds.upper",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )


def resolve_palette_cmap(
    palette_name: str,
) -> mpl_colors.Colormap:
    validate_types.ensure_nonempty_string(
        param=palette_name,
        param_name="palette_name",
    )
    if palette_name in _BUILTIN_PALETTES:
        return _BUILTIN_PALETTES[palette_name]
    else:
        return matplotlib.colormaps[palette_name]


def subset_palette(
    *,
    palette_cmap: mpl_colors.Colormap,
    palette_bounds: bounds_types.IncreasingBounds,
    palette_label: str,
) -> mpl_colors.Colormap:
    ensure_palette_bounds_in_unit_interval(palette_bounds)
    if (palette_bounds.lower == 0.0) and (palette_bounds.upper == 1.0):
        return palette_cmap
    else:
        ## look-up table size should have 256 values; match 8-bit color depth (this exceeds perceptual resolution)
        sampled_colors = palette_cmap(
            numpy.linspace(
                start=palette_bounds.lower,
                stop=palette_bounds.upper,
                num=256,
            ),
        )
        return mpl_colors.LinearSegmentedColormap.from_list(
            name=palette_label,
            colors=sampled_colors,
            N=256,
        )


##
## === BUILTIN PALETTES
##


def _make_builtin_palette(
    *,
    name: str,
    colors: list[str],
) -> tuple[str, mpl_colors.Colormap]:
    """Create a named colormap and return (name, cmap) for use as a _BUILTIN_PALETTES entry."""
    cmap = mpl_colors.LinearSegmentedColormap.from_list(
        name=name,
        colors=colors,
        N=256,
    )
    return (name, cmap)


_BUILTIN_PALETTES: dict[str, mpl_colors.Colormap] = dict(
    [
        _make_builtin_palette(
            name="blue-white-red",
            colors=["#024f92", "#067bf1", "#d4d4d4", "#f65d25", "#A41409"],
        ),
        _make_builtin_palette(
            name="white-brown",
            colors=["#fdfdfd", "#f49325", "#010101"],
        ),
        _make_builtin_palette(
            name="purple-white-green",
            colors=["#68287d", "#d0a7c7", "#f2f0e0", "#d5e370", "#275b0e"],
        ),
        _make_builtin_palette(
            name="pink-white-green",
            colors=[
                "#c51b7d",
                "#f1b6da",
                "#f7f7f7",
                "#b8e186",
                "#4d9221",
            ],
        ),
    ],
)

##
## === BASE PALETTE
##


@dataclass(
    frozen=True,
    kw_only=True,
)
class ColorPalette(ABC):
    """
    Abstract base for all color palette types.

    Subclasses must implement `mpl_norm` and `mpl_cmap`, and expose
    a `palette_bounds` field.
    """

    _base_cmap: mpl_colors.Colormap = dataclasses.field(
        hash=False,  # colormaps are not hashable
        compare=False,  # equality should reflect construction args
        repr=False,  # colormap repr is large and uninformative
    )

    @property
    @abstractmethod
    def mpl_norm(
        self,
    ) -> mpl_colors.Normalize:
        ...

    @property
    @abstractmethod
    def mpl_cmap(
        self,
    ) -> mpl_colors.Colormap:
        ...

    def with_palette_bounds(
        self,
        palette_bounds: bounds_types.IncreasingBounds,
    ) -> "ColorPalette":
        return dataclasses.replace(
            self,
            palette_bounds=palette_bounds,
        )

    def get_color(
        self,
        value: float,
    ) -> annotate_panel.ColorType:
        """Return the RGBA color `value` maps to, composing `mpl_norm` and `mpl_cmap`."""
        return self.mpl_cmap(self.mpl_norm(value))


## } MODULE
