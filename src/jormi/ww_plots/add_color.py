## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

## third-party
import matplotlib.cm as mpl_cm
import matplotlib.colorbar as mpl_colorbar

## personal
from heimdall import bounds_types, validate_types

## local
from jormi.ww_plots import (
    annotate_panel,
    color_palettes,
    manage_figure,
    style_figure,
)
from jormi.ww_types import box_positions
from jormi.ww_validation import validate_box_positions

##
## === PALETTE CONFIGS
##


@dataclasses.dataclass
class SequentialPaletteConfig:
    """Lightweight config for a sequential (single-direction) palette."""

    palette_name: str = "cmr.arctic"
    palette_bounds: bounds_types.IncreasingBounds = color_palettes.FULL_PALETTE_BOUNDS


@dataclasses.dataclass
class DivergingPaletteConfig:
    """Lightweight config for a diverging (two-sided) palette."""

    mid_value: float = 0.0
    palette_name: str = "blue-white-red"
    palette_bounds: bounds_types.IncreasingBounds = color_palettes.FULL_PALETTE_BOUNDS


@dataclasses.dataclass
class DiscretePaletteConfig:
    """Lightweight config for a discrete (binned) palette."""

    bin_edges: tuple[float, ...]
    palette_name: str = "cmr.arctic"
    palette_bounds: bounds_types.IncreasingBounds = color_palettes.FULL_PALETTE_BOUNDS


ContinuousPaletteConfig = SequentialPaletteConfig | DivergingPaletteConfig
PaletteConfig = SequentialPaletteConfig | DivergingPaletteConfig | DiscretePaletteConfig


def create_continuous_palette_config(
    *,
    pivot_value: float | None,
    value_bounds: bounds_types.IncreasingBounds,
    sequential_palette_name: str = SequentialPaletteConfig.palette_name,
    diverging_palette_name: str = DivergingPaletteConfig.palette_name,
    palette_bounds: bounds_types.IncreasingBounds = color_palettes.FULL_PALETTE_BOUNDS,
) -> ContinuousPaletteConfig:
    """
    Choose a sequential or diverging config, centred at `pivot_value` when there is one.

    `pivot_value` is the pivot for whatever `value_bounds` actually describes, not necessarily
    a fixed fact about the underlying quantity: eg. log10 of a strictly-positive quantity
    diverges around 0 even though the raw quantity has no pivot, so a caller resolves which
    pivot value applies to the values it is about to plot.

    Falls back to sequential when `value_bounds` does not straddle `pivot_value`: a signed
    quantity can still have an instance that comes out one-sided, which a diverging palette
    cannot render regardless of what the quantity looks like overall. A flat quantity (eg. a
    uniform initial condition) has equal `value_bounds.lower` and `value_bounds.upper`, which
    falls back the same way rather than being rejected: nothing can straddle bounds with no width.
    """
    validate_types.ensure_type(
        param=value_bounds,
        valid_types=bounds_types.IncreasingBounds,
        param_name="value_bounds",
    )
    if (pivot_value is None) or not (value_bounds.lower < pivot_value < value_bounds.upper):
        return SequentialPaletteConfig(
            palette_name=sequential_palette_name,
            palette_bounds=palette_bounds,
        )
    else:
        return DivergingPaletteConfig(
            mid_value=pivot_value,
            palette_name=diverging_palette_name,
            palette_bounds=palette_bounds,
        )


def _as_required_value_bounds(
    *,
    config: PaletteConfig,
    value_bounds: bounds_types.IncreasingBounds | None,
) -> bounds_types.IncreasingBounds:
    """Raise ValueError if `value_bounds` is not given; a continuous palette has no default."""
    if value_bounds is None:
        raise ValueError(f"a {type(config).__name__} spans `value_bounds`, so they must be given.")
    return value_bounds


def make_palette(
    *,
    config: PaletteConfig,
    value_bounds: bounds_types.IncreasingBounds | None = None,
) -> color_palettes.ColorPalette:
    """
    Construct a ColorPalette from a PaletteConfig and data-driven value bounds.
    For full control over palette construction, use the palette classes directly.

    A continuous palette spans `value_bounds`, so it must be given them. A discrete palette
    is bounded by its own `bin_edges` instead, so passing it bounds is a contradiction
    rather than something to quietly ignore.
    """
    match config:
        case SequentialPaletteConfig():
            return color_palettes.SequentialPalette.from_name(
                palette_name=config.palette_name,
                palette_bounds=config.palette_bounds,
                value_bounds=_as_required_value_bounds(
                    config=config,
                    value_bounds=value_bounds,
                ),
            )
        case DivergingPaletteConfig():
            return color_palettes.DivergingPalette.from_name(
                palette_name=config.palette_name,
                palette_bounds=config.palette_bounds,
                value_bounds=_as_required_value_bounds(
                    config=config,
                    value_bounds=value_bounds,
                ),
                mid_value=config.mid_value,
            )
        case DiscretePaletteConfig():
            if value_bounds is not None:
                raise ValueError(
                    "`value_bounds` cannot apply to a DiscretePaletteConfig; its `bin_edges`"
                    " already bound the palette.",
                )
            return color_palettes.DiscretePalette.from_name(
                palette_name=config.palette_name,
                palette_bounds=config.palette_bounds,
                bin_edges=config.bin_edges,
            )


##
## === INTERNAL HELPERS
##

_Side = box_positions.Positions.Side

_SIDE_TO_ORIENTATION: dict[_Side, str] = {
    _Side.Top: "horizontal",
    _Side.Left: "vertical",
    _Side.Right: "vertical",
    _Side.Bottom: "horizontal",
}


def _get_colorbar_gap_pt(
    *,
    colorbar_side: _Side,
    colorbar_gap_pt: float | None,
    figure_params: style_figure.FigureParams,
) -> float:
    """
    The gap between a panel and its colorbar, in pt.

    A colorbar is placed as a panel neighbouring its own, so an unset gap is the one the
    figure already spaces its panels by: the column gap beside a panel, the row gap above
    or below one.
    """
    if colorbar_gap_pt is None:
        panel_gaps = figure_params.colorbar_layout.gap
        if panel_gaps is None:
            panel_gaps = figure_params.figure_layout.panel_gaps
        is_beside_panel = colorbar_side in (_Side.Left, _Side.Right)
        if is_beside_panel:
            colorbar_gap_pt = panel_gaps.col_pt
        else:
            colorbar_gap_pt = panel_gaps.row_pt
    validate_types.ensure_finite_float(
        param=colorbar_gap_pt,
        param_name="colorbar_gap_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    return colorbar_gap_pt


def _compute_colorbar_gap_fraction(
    *,
    panel: manage_figure.Panel,
    colorbar_side: _Side,
    colorbar_gap_pt: float | None,
    figure_params: style_figure.FigureParams,
) -> float:
    """
    Convert the gap between a panel and its colorbar (in pt) into the share of the figure
    Matplotlib places panels in.
    """
    is_beside_panel = colorbar_side in (_Side.Left, _Side.Right)
    resolved_gap_pt = _get_colorbar_gap_pt(
        colorbar_side=colorbar_side,
        colorbar_gap_pt=colorbar_gap_pt,
        figure_params=figure_params,
    )
    ## the root figure, since a gap in pt is measured against the page the figure is drawn at
    figure = manage_figure.get_figure(
        panels=[panel],
        param_name="panel",
    )
    figure_size = manage_figure.FigureSize(figure=figure)
    if is_beside_panel:
        figure_length_pt = figure_size.width_pt
    else:
        figure_length_pt = figure_size.height_pt
    return resolved_gap_pt / figure_length_pt


def _compute_colorbar_inner_gap_fraction(
    *,
    panel: manage_figure.Panel,
    colorbar_side: _Side,
    colorbar_inner_gap_pt: float,
) -> float:
    """Convert the gap between two bars sharing an edge (in pt) into the share of the figure along that edge."""
    figure = manage_figure.get_figure(
        panels=[panel],
        param_name="panel",
    )
    figure_size = manage_figure.FigureSize(figure=figure)
    if colorbar_side in (_Side.Left, _Side.Right):
        figure_edge_length_pt = figure_size.height_pt
    else:
        figure_edge_length_pt = figure_size.width_pt
    return colorbar_inner_gap_pt / figure_edge_length_pt


def _place_colorbar_label_and_ticks(
    *,
    colorbar: mpl_colorbar.Colorbar,
    label: str | None,
    colorbar_side: _Side,
    text_size_pt: int | float,
    label_gap_pt: float,
) -> None:
    if colorbar_side in (_Side.Left, _Side.Right):
        axis = colorbar.ax.yaxis
        if label:
            colorbar.set_label(
                label=label,
                fontsize=text_size_pt,
                labelpad=label_gap_pt,
                rotation=90,
            )
            axis.set_label_position(colorbar_side)  # pyright: ignore[reportArgumentType]
        axis.set_ticks_position(colorbar_side)  # pyright: ignore[reportArgumentType]
    elif colorbar_side in (_Side.Top, _Side.Bottom):
        axis = colorbar.ax.xaxis
        if label:
            colorbar.set_label(
                label=label,
                fontsize=text_size_pt,
                labelpad=label_gap_pt,
            )
            axis.set_label_position(colorbar_side)  # pyright: ignore[reportArgumentType]
            if colorbar_side == _Side.Top:
                axis.label.set_verticalalignment("bottom")
        axis.set_ticks_position(colorbar_side)  # pyright: ignore[reportArgumentType]
    else:
        raise ValueError(
            f"unexpected colorbar_side: {colorbar_side!r}.",
        )  # pyright: ignore[reportUnreachable]


##
## === ADD COLORBAR
##


def add_colorbar(
    *,
    panels: manage_figure.Panel | manage_figure.PanelGrid,
    palette: color_palettes.ColorPalette,
    label: str | None = None,
    colorbar_side: box_positions.Positions.PositionLike = box_positions.Positions.Side.Right,
    colorbar_length_fraction: float = 1.0,
    colorbar_alignment: box_positions.Positions.PositionLike = box_positions.Positions.Center.Center,
    colorbar_inner_gap_pt: float = 0.0,
    colorbar_aspect_ratio: float | None = None,
    colorbar_gap_pt: float | None = None,
    label_gap_pt: float | None = None,
    text_size_pt: int | float | None = None,
    figure_params: style_figure.FigureParams | None = None,
) -> mpl_colorbar.Colorbar:
    """
    Add a colorbar next to `panels`.

    `colorbar_length_fraction` is a share of what the bar describes; `colorbar_aspect_ratio`
    is its length over its thickness, so a bar keeps its proportions whatever it spans.
    `colorbar_alignment` places a shortened bar along its edge: centred, or flush with one end,
    so two bars can share an edge `colorbar_inner_gap_pt` apart. `colorbar_gap_pt` defaults to
    the panel gap the figure already uses, `text_size_pt` to the active axis-label size, and
    `label_gap_pt` to the active tick-to-axis-label gap.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    if text_size_pt is None:
        text_size_pt = figure_params.text_size_params.axis_label_size_pt
    if label_gap_pt is None:
        label_gap_pt = figure_params.frame_params.axis_label_gap_pt
    ## validate numeric params
    validate_types.ensure_finite_float(
        param=colorbar_length_fraction,
        param_name="colorbar_length_fraction",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    validate_types.ensure_finite_float(
        param=label_gap_pt,
        param_name="label_gap_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    validate_types.ensure_finite_scalar(
        param=text_size_pt,
        param_name="text_size_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    colorbar_side = validate_box_positions.as_box_side(side=colorbar_side)
    if colorbar_side in (box_positions.Positions.Side.Top, box_positions.Positions.Side.Bottom):
        resolved_colorbar_alignment = validate_box_positions.as_mpl_ha(colorbar_alignment)
    else:
        resolved_colorbar_alignment = validate_box_positions.as_mpl_va(colorbar_alignment)
    validate_types.ensure_finite_float(
        param=colorbar_inner_gap_pt,
        param_name="colorbar_inner_gap_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    colorbar_orientation = _SIDE_TO_ORIENTATION[colorbar_side]
    neighbouring_panels = manage_figure.as_panel_list(panels=panels)
    manage_figure.get_figure(panels=neighbouring_panels)
    panel = neighbouring_panels[0]
    if colorbar_aspect_ratio is None:
        colorbar_aspect_ratio = figure_params.colorbar_layout.aspect_ratio
    validate_types.ensure_finite_float(
        param=colorbar_aspect_ratio,
        param_name="colorbar_aspect_ratio",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    panel_bounds = manage_figure.compute_neighbour_panel_fractional_bounds(
        neighbouring_panels=neighbouring_panels,
        side=colorbar_side,
        gap_fraction=_compute_colorbar_gap_fraction(
            panel=panel,
            colorbar_side=colorbar_side,
            colorbar_gap_pt=colorbar_gap_pt,
            figure_params=figure_params,
        ),
        length_fraction=colorbar_length_fraction,
        alignment=resolved_colorbar_alignment,
        inner_gap_fraction=_compute_colorbar_inner_gap_fraction(
            panel=panel,
            colorbar_side=colorbar_side,
            colorbar_inner_gap_pt=colorbar_inner_gap_pt,
        ),
        thickness_fraction=manage_figure.compute_colorbar_thickness_fraction(
            neighbouring_panels=neighbouring_panels,
            side=colorbar_side,
            length_fraction=colorbar_length_fraction,
            aspect_ratio=colorbar_aspect_ratio,
        ),
    )
    colorbar_panel = panel.figure.add_axes(
        (
            panel_bounds.x_min_fraction,
            panel_bounds.y_min_fraction,
            panel_bounds.x_width_fraction,
            panel_bounds.y_width_fraction,
        ),
    )
    ## a bar is placed beyond its panel, so a figure fitted to its contents has to know the
    ## bar is there: to leave room for it, and to place it again once the panels have moved
    manage_figure.register_colorbar(
        colorbar_panel=colorbar_panel,
        neighbouring_panels=neighbouring_panels,
        side=colorbar_side,
        length_fraction=colorbar_length_fraction,
        alignment=resolved_colorbar_alignment,
        inner_gap_pt=colorbar_inner_gap_pt,
        aspect_ratio=colorbar_aspect_ratio,
        gap_pt=_get_colorbar_gap_pt(
            colorbar_side=colorbar_side,
            colorbar_gap_pt=colorbar_gap_pt,
            figure_params=figure_params,
        ),
    )
    colorbar_mappable = mpl_cm.ScalarMappable(
        norm=palette.mpl_norm,
        cmap=palette.mpl_cmap,
    )
    ## required by mpl to suppress warning when ScalarMappable has no data
    colorbar_mappable.set_array([])
    colorbar = panel.figure.colorbar(
        mappable=colorbar_mappable,
        cax=colorbar_panel,
        orientation=colorbar_orientation,
    )
    _place_colorbar_label_and_ticks(
        colorbar=colorbar,
        label=label,
        colorbar_side=colorbar_side,
        text_size_pt=text_size_pt,
        label_gap_pt=label_gap_pt,
    )
    return colorbar


##
## === ADD INSET COLORBAR
##

_Corner = box_positions.Positions.Corner

## the bar's ticks and label face into the panel, away from the panel edge it sits against
_CORNER_TO_LABEL_SIDE: dict[_Corner, _Side] = {
    _Corner.TopLeft: _Side.Bottom,
    _Corner.TopRight: _Side.Bottom,
    _Corner.BottomLeft: _Side.Top,
    _Corner.BottomRight: _Side.Top,
}


def _compute_panel_size_pt(
    *,
    panel: manage_figure.Panel,
) -> tuple[float, float]:
    """The width and height of `panel`, in pt."""
    figure = manage_figure.get_figure(
        panels=[panel],
        param_name="panel",
    )
    figure_size = manage_figure.FigureSize(figure=figure)
    panel_bounds = panel.get_position()
    return (
        panel_bounds.width * figure_size.width_pt,
        panel_bounds.height * figure_size.height_pt,
    )


def add_inset_colorbar(
    *,
    panel: manage_figure.Panel,
    palette: color_palettes.ColorPalette,
    label: str | None = None,
    colorbar_corner: box_positions.Positions.PositionLike = _Corner.TopLeft,
    colorbar_length_fraction: float = 0.45,
    colorbar_aspect_ratio: float | None = None,
    corner_gaps_pt: tuple[float, float] | None = None,
    label_gap_pt: float | None = None,
    text_size_pt: int | float | None = None,
    box_alpha: float = 0.0,
    box_color: annotate_panel.ColorType | None = None,
    box_padding_em: float = 0.3,
    box_edge_fade_em: float = 0.0,
    figure_params: style_figure.FigureParams | None = None,
) -> mpl_colorbar.Colorbar:
    """
    Add a horizontal colorbar inside `panel`, in `colorbar_corner`.

    Unlike `add_colorbar`, the bar sits within the panel, so the figure leaves no room for it
    and it moves with the panel. Its ticks and label face into the panel. `colorbar_length_fraction`
    is a share of the panel width; `corner_gaps_pt` is the (horizontal, vertical) space between the
    bar and the panel edges at the corner, defaulting to the gaps an outside colorbar leaves. The thickness is set
    from the panel's shape when the bar is added, so it keeps its proportions as long as the
    panel keeps its aspect ratio, as panels made with `panel_aspect_ratio` do. A nonzero
    `box_alpha` draws a box behind the bar, its ticks and its label, as `annotate_panel.add_box_around` does.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    if text_size_pt is None:
        text_size_pt = figure_params.text_size_params.axis_label_size_pt
    if label_gap_pt is None:
        label_gap_pt = figure_params.frame_params.axis_label_gap_pt
    if colorbar_aspect_ratio is None:
        colorbar_aspect_ratio = figure_params.colorbar_layout.aspect_ratio
    validate_types.ensure_finite_float(
        param=colorbar_length_fraction,
        param_name="colorbar_length_fraction",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    if colorbar_length_fraction > 1.0:
        raise ValueError(
            f"`colorbar_length_fraction` must be at most 1; got {colorbar_length_fraction}.",
        )
    validate_types.ensure_finite_float(
        param=colorbar_aspect_ratio,
        param_name="colorbar_aspect_ratio",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    validate_types.ensure_finite_float(
        param=label_gap_pt,
        param_name="label_gap_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    colorbar_corner = validate_box_positions.as_box_corner(corner=colorbar_corner)
    if corner_gaps_pt is None:
        corner_gap_x_pt = None
        corner_gap_y_pt = None
    else:
        corner_gap_x_pt, corner_gap_y_pt = corner_gaps_pt
    resolved_gap_x_pt = _get_colorbar_gap_pt(
        colorbar_side=_Side.Left,
        colorbar_gap_pt=corner_gap_x_pt,
        figure_params=figure_params,
    )
    resolved_gap_y_pt = _get_colorbar_gap_pt(
        colorbar_side=_Side.Top,
        colorbar_gap_pt=corner_gap_y_pt,
        figure_params=figure_params,
    )
    panel_width_pt, panel_height_pt = _compute_panel_size_pt(panel=panel)
    thickness_pt = colorbar_length_fraction * panel_width_pt / colorbar_aspect_ratio
    thickness_fraction = thickness_pt / panel_height_pt
    gap_x_fraction = resolved_gap_x_pt / panel_width_pt
    gap_y_fraction = resolved_gap_y_pt / panel_height_pt
    if colorbar_corner in (_Corner.TopLeft, _Corner.BottomLeft):
        x_min_fraction = gap_x_fraction
    else:
        x_min_fraction = 1.0 - gap_x_fraction - colorbar_length_fraction
    if colorbar_corner in (_Corner.TopLeft, _Corner.TopRight):
        y_min_fraction = 1.0 - gap_y_fraction - thickness_fraction
    else:
        y_min_fraction = gap_y_fraction
    colorbar_panel = panel.inset_axes(
        (
            x_min_fraction,
            y_min_fraction,
            colorbar_length_fraction,
            thickness_fraction,
        ),
    )
    colorbar_mappable = mpl_cm.ScalarMappable(
        norm=palette.mpl_norm,
        cmap=palette.mpl_cmap,
    )
    ## required by mpl to suppress warning when ScalarMappable has no data
    colorbar_mappable.set_array([])
    colorbar = panel.figure.colorbar(
        mappable=colorbar_mappable,
        cax=colorbar_panel,
        orientation="horizontal",
    )
    _place_colorbar_label_and_ticks(
        colorbar=colorbar,
        label=label,
        colorbar_side=_CORNER_TO_LABEL_SIDE[colorbar_corner],
        text_size_pt=text_size_pt,
        label_gap_pt=label_gap_pt,
    )
    if box_alpha != 0.0:
        annotate_panel.add_box_around(
            panel=panel,
            artist=colorbar_panel,
            alpha=box_alpha,
            color=box_color,
            padding_em=box_padding_em,
            edge_fade_em=box_edge_fade_em,
            figure_params=figure_params,
        )
    return colorbar


## } MODULE
