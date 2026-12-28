## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import typing

## third-party
import numpy

from matplotlib import artist as mpl_artist
from matplotlib import collections as mpl_collections
from matplotlib import colors as mpl_colors
from matplotlib import image as mpl_image
from matplotlib import legend as mpl_legend
from matplotlib import lines as mpl_lines
from matplotlib import patches as mpl_patches
from matplotlib import text as mpl_text
from matplotlib import transforms as mpl_transforms
from matplotlib import typing as mpl_typing
from matplotlib.backend_bases import RendererBase as mpl_RendererBase
from numpy import typing as numpy_typing

## personal
from heimdall import validate_arrays, validate_types

## local
from jormi.ww_plots import manage_figure, style_figure
from jormi.ww_validation import validate_box_positions
from jormi.ww_types import box_positions

##
## === COLOUR TYPE
##

ColorType = str | tuple[float, float, float] | tuple[float, float, float, float]

##
## === VALID ARTISTS
##

_VALID_MARKERS: list[str] = [
    ".",  # point
    "o",  # circle
    "s",  # square
    "D",  # diamond
    "^",  # triangle up
    "v",  # triangle down
]
_VALID_LINES: list[mpl_typing.LineStyleType] = [
    "-",  # solid
    "--",  # dashed
    "-.",  # dash-dot
    ":",  # dotted
]

## by default a box sits above the plotted data and below text, which Matplotlib draws at 3
_BOX_ZORDER: float = 2.9

##
## === BOXES
##


def _compute_edge_fade_alphas(
    *,
    width_px: int,
    height_px: int,
    edge_fade_px: float,
    alpha: float,
) -> numpy_typing.NDArray[numpy.float64]:
    """Return the opacity of each pixel, rising linearly from zero at the box edge to `alpha` across a band `edge_fade_px` wide; the band also rounds the corners."""
    half_width = 0.5 * width_px
    half_height = 0.5 * height_px
    corner_radius = min(edge_fade_px, half_width, half_height)
    x_offsets = numpy.abs(numpy.arange(width_px) + 0.5 - half_width) - (half_width - corner_radius)
    y_offsets = numpy.abs(numpy.arange(height_px) + 0.5 - half_height) - (half_height - corner_radius)
    x_grid, y_grid = numpy.meshgrid(x_offsets, y_offsets)
    outside_distances = numpy.hypot(
        numpy.maximum(x_grid, 0.0),
        numpy.maximum(y_grid, 0.0),
    )
    inside_distances = numpy.minimum(
        numpy.maximum(x_grid, y_grid),
        0.0,
    )
    distances_from_edge = corner_radius - outside_distances - inside_distances
    fade_fractions = numpy.clip(
        distances_from_edge / edge_fade_px,
        0.0,
        1.0,
    )
    return alpha * fade_fractions


class _FadedBox(mpl_image.BboxImage):
    """
    A box whose opacity fades to zero at its edge, redrawn at its current size on every draw.

    Redrawing keeps the fade the same width in pt when saving refits the figure or changes its resolution.
    """

    def __init__(
        self,
        *,
        bbox: mpl_transforms.BboxBase | typing.Callable[[mpl_RendererBase | None], mpl_transforms.Bbox],
        color: ColorType,
        alpha: float,
        edge_fade_pt: float,
        zorder: float,
    ):
        super().__init__(
            bbox,
            interpolation="bilinear",
            origin="lower",
        )
        self._rgb = mpl_colors.to_rgb(color)
        self._box_alpha = alpha
        self._edge_fade_pt = edge_fade_pt
        self.set_zorder(zorder)
        ## Matplotlib checks for data before it asks for the image, which is built at its drawn size
        placeholder_rgba = numpy.zeros((1, 1, 4))
        self.set_data(placeholder_rgba)

    def make_image(
        self,
        renderer: mpl_RendererBase,
        magnification: float = 1.0,
        unsampled: bool = False,
    ) -> tuple[numpy_typing.NDArray[typing.Any], float, float, mpl_transforms.Affine2D]:
        window_extent = self.get_window_extent(renderer)
        width_px = max(int(numpy.ceil(window_extent.width)), 1)
        height_px = max(int(numpy.ceil(window_extent.height)), 1)
        edge_fade_px = float(renderer.points_to_pixels(self._edge_fade_pt))  # pyright: ignore[reportArgumentType]
        edge_fade_alphas = _compute_edge_fade_alphas(
            width_px=width_px,
            height_px=height_px,
            edge_fade_px=edge_fade_px,
            alpha=self._box_alpha,
        )
        rgba_sarray = numpy.zeros((height_px, width_px, 4))
        rgba_sarray[..., :3] = self._rgb
        rgba_sarray[..., 3] = edge_fade_alphas
        self.set_data(rgba_sarray)
        return super().make_image(
            renderer,
            magnification,
            unsampled,
        )


class _OutlinedBox(mpl_patches.FancyBboxPatch):
    """A solid box with a rounded outline, refitted to `measure_extent` on every draw."""

    def __init__(
        self,
        *,
        measure_extent: typing.Callable[[mpl_RendererBase | None], mpl_transforms.Bbox],
        corner_radius_pt: float,
        color: ColorType,
        edge_color: ColorType,
        alpha: float,
        zorder: float,
    ):
        super().__init__(
            (0.0, 0.0),
            0.0,
            0.0,
            boxstyle="round,pad=0",
            transform=mpl_transforms.IdentityTransform(),
            facecolor=color,
            edgecolor=edge_color,
            alpha=alpha,
            zorder=zorder,
        )
        self._measure_extent = measure_extent
        self._corner_radius_pt = corner_radius_pt

    def draw(
        self,
        renderer: mpl_RendererBase,
    ) -> None:
        box_extent = self._measure_extent(renderer)
        corner_radius_px = float(renderer.points_to_pixels(self._corner_radius_pt))  # pyright: ignore[reportArgumentType]
        self.set_bounds(
            box_extent.x0,
            box_extent.y0,
            box_extent.width,
            box_extent.height,
        )
        self.set_boxstyle(
            "round",
            pad=0.0,
            rounding_size=corner_radius_px,
        )
        super().draw(renderer)


def add_box(
    *,
    panel: manage_figure.Panel,
    bounds_fraction: tuple[float, float, float, float],
    alpha: float = 0.5,
    color: ColorType | None = None,
    edge_fade_em: float = 0.0,
    zorder: float = _BOX_ZORDER,
    figure_params: style_figure.FigureParams | None = None,
) -> mpl_image.BboxImage | mpl_patches.Rectangle:
    """
    Draw a box over `panel`; by default above its data and below its text.

    `bounds_fraction` is (x, y, width, height) in the coordinates of the panel itself, so the
    box moves and resizes with the panel. Along its edge, a band `edge_fade_em` wide fades in
    from clear to `alpha`, measured in multiples of the active annotation text size; at zero
    the box is solid with square corners. The colour defaults
    to the active theme background, and the box leaves the axis limits alone. A `zorder`
    below 1 puts the box behind scatter points and patches, and below 0 behind images too.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    if color is None:
        color = figure_params.theme_params.background_color
    validate_types.ensure_tuple_of_floats(
        param=bounds_fraction,
        param_name="bounds_fraction",
        seq_length=4,
    )
    for param_name, param_value in zip(
        (
            "bounds_fraction[2]",
            "bounds_fraction[3]",
        ),
            bounds_fraction[2:],
    ):
        validate_types.ensure_finite_float(
            param=param_value,
            param_name=param_name,
            allow_none=False,
            require_positive=True,
            allow_zero=False,
        )
    validate_types.ensure_in_bounds(
        param=alpha,
        param_name="alpha",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    validate_types.ensure_finite_float(
        param=edge_fade_em,
        param_name="edge_fade_em",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    x_min, y_min, width, height = bounds_fraction
    if edge_fade_em == 0.0:
        rectangle = mpl_patches.Rectangle(
            (x_min, y_min),
            width,
            height,
            transform=panel.transAxes,
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zorder=zorder,
        )
        panel.add_artist(rectangle)
        return rectangle
    else:
        box_bounds = mpl_transforms.Bbox.from_bounds(
            x_min,
            y_min,
            width,
            height,
        )
        edge_fade_pt = edge_fade_em * figure_params.text_size_params.annotation_size_pt
        faded_box = _FadedBox(
            bbox=mpl_transforms.TransformedBbox(
                box_bounds,
                panel.transAxes,
            ),
            color=color,
            alpha=alpha,
            edge_fade_pt=edge_fade_pt,
            zorder=zorder,
        )
        panel.add_artist(faded_box)
        return faded_box


def add_box_around(
    *,
    panel: manage_figure.Panel,
    artist: mpl_artist.Artist,
    alpha: float = 0.5,
    color: ColorType | None = None,
    padding_em: float = 0.3,
    edge_fade_em: float = 0.0,
    zorder: float = _BOX_ZORDER,
    figure_params: style_figure.FigureParams | None = None,
) -> mpl_image.BboxImage | mpl_patches.FancyBboxPatch:
    """
    Draw a box on `panel` around everything `artist` draws, such as an inset colorbar with its ticks and label.

    The box is measured each time the figure is drawn, so it still fits after saving refits the figure.
    It wraps the artist with `padding_em` on every side; along its edge, a band `edge_fade_em` wide
    fades in from clear to `alpha`. Both are in multiples of the active annotation text size. At zero
    fade the box is solid with a rounded outline, as `add_text` draws its box; a faded box has no
    outline. The colour defaults to the active theme background and the outline to its foreground.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    if color is None:
        color = figure_params.theme_params.background_color
    validate_types.ensure_in_bounds(
        param=alpha,
        param_name="alpha",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    for param_name, param_value in zip(
        (
            "padding_em",
            "edge_fade_em",
        ),
        (
            padding_em,
            edge_fade_em,
        ),
    ):
        validate_types.ensure_finite_float(
            param=param_value,
            param_name=param_name,
            allow_none=False,
            require_positive=True,
            allow_zero=True,
        )
    annotation_size_pt = figure_params.text_size_params.annotation_size_pt
    padding_pt = padding_em * annotation_size_pt
    edge_fade_pt = edge_fade_em * annotation_size_pt

    def measure_box_extent(
        renderer: mpl_RendererBase | None,
    ) -> mpl_transforms.Bbox:
        if renderer is None:
            renderer = panel.figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
        artist_extent = artist.get_tightbbox(renderer)
        if artist_extent is None:
            artist_extent = mpl_transforms.Bbox.null()
        padding_px = float(renderer.points_to_pixels(padding_pt))  # pyright: ignore[reportArgumentType, reportOptionalMemberAccess]
        return artist_extent.padded(padding_px)

    if edge_fade_em == 0.0:
        outlined_box = _OutlinedBox(
            measure_extent=measure_box_extent,
            corner_radius_pt=padding_pt,
            color=color,
            edge_color=figure_params.theme_params.foreground_color,
            alpha=alpha,
            zorder=zorder,
        )
        panel.add_artist(outlined_box)
        return outlined_box
    else:
        faded_box = _FadedBox(
            bbox=measure_box_extent,
            color=color,
            alpha=alpha,
            edge_fade_pt=edge_fade_pt,
            zorder=zorder,
        )
        panel.add_artist(faded_box)
        return faded_box


def _add_faded_text_box(
    *,
    panel: manage_figure.Panel,
    text: mpl_text.Text,
    color: ColorType,
    alpha: float,
    padding_pt: float,
    edge_fade_pt: float,
) -> None:
    """
    Draw a faded box behind `text`, pinned to its anchor point and sized in inches, as the text is.

    Text keeps its size when saving refits the figure, so the box measured now still fits it then.
    """
    figure = panel.figure
    renderer = figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
    text_extent = text.get_window_extent(renderer=renderer)
    padding_px = padding_pt * figure.dpi / 72.0
    anchor_px = panel.transAxes.transform(text.get_position())
    lower_corner_inches = (numpy.array([text_extent.x0, text_extent.y0]) - padding_px - anchor_px) / figure.dpi
    upper_corner_inches = (numpy.array([text_extent.x1, text_extent.y1]) + padding_px - anchor_px) / figure.dpi
    box_bounds = mpl_transforms.Bbox(
        [
            lower_corner_inches,
            upper_corner_inches,
        ],
    )
    ## `transAxes` maps panel fractions to pixels affinely, which is what the translation needs
    axes_transform = typing.cast(mpl_transforms.Affine2DBase, panel.transAxes)
    anchor_translation = mpl_transforms.ScaledTranslation(
        *text.get_position(),
        axes_transform,
    )
    anchored_transform = figure.dpi_scale_trans + anchor_translation
    faded_box = _FadedBox(
        bbox=mpl_transforms.TransformedBbox(
            box_bounds,
            anchored_transform,
        ),
        color=color,
        alpha=alpha,
        edge_fade_pt=edge_fade_pt,
        zorder=_BOX_ZORDER,
    )
    panel.add_artist(faded_box)


##
## === AXIS ANNOTATIONS
##


def add_text(
    *,
    panel: manage_figure.Panel,
    x_pos_fraction: float,
    y_pos_fraction: float,
    label: str,
    x_alignment: box_positions.Positions.PositionLike = box_positions.Positions.Center.Center,
    y_alignment: box_positions.Positions.PositionLike = box_positions.Positions.Center.Center,
    text_size_pt: float | None = None,
    text_color: ColorType | None = None,
    box_alpha: float = 0.0,
    box_color: ColorType | None = None,
    box_padding_em: float = 0.3,
    box_edge_fade_em: float = 0.0,
    box_corner_style: str = "round",
    rotate_deg: float | None = None,
    figure_params: style_figure.FigureParams | None = None,
):
    """
    Add a text label to a panel at a position given in panel coordinates [0, 1].
    A background box is drawn when `box_alpha > 0`.

    `text_size_pt` defaults to the active annotation text size, and the colours to the
    active theme, so a label stays legible when the theme changes. The box wraps the text
    with `box_padding_em` on every side, in multiples of the text size. Along its edge, a band
    `box_edge_fade_em` wide fades in from clear to `box_alpha`, so the text sits on the full
    `box_alpha` while the band is no wider than the padding. At zero fade the box is solid and
    outlined; a faded box has no outline and cannot follow rotated text.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    theme_params = figure_params.theme_params
    if text_size_pt is None:
        text_size_pt = figure_params.text_size_params.annotation_size_pt
    if text_color is None:
        text_color = theme_params.foreground_color
    if box_color is None:
        box_color = theme_params.background_color
    ## validate position in panel coordinates [0, 1]
    validate_types.ensure_in_bounds(
        param=x_pos_fraction,
        param_name="x_pos_fraction",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    validate_types.ensure_in_bounds(
        param=y_pos_fraction,
        param_name="y_pos_fraction",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    ## validate text style
    validate_types.ensure_finite_scalar(
        param=text_size_pt,
        param_name="text_size_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    ## validate box opacity and fade; box is not drawn if alpha is zero
    validate_types.ensure_in_bounds(
        param=box_alpha,
        param_name="box_alpha",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    validate_types.ensure_finite_float(
        param=box_edge_fade_em,
        param_name="box_edge_fade_em",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    ## validate optional rotation
    validate_types.ensure_finite_float(
        param=rotate_deg,
        param_name="rotate_deg",
        allow_none=True,
    )
    box_is_drawn = (box_alpha > 0.0)
    box_is_faded = box_is_drawn and (box_edge_fade_em > 0.0)
    text_is_rotated = (rotate_deg is not None) and (rotate_deg != 0.0)
    if box_is_faded and text_is_rotated:
        raise ValueError("a faded box cannot follow rotated text; set `box_edge_fade_em` to 0 or drop `rotate_deg`.")
    x_anchor = validate_box_positions.as_mpl_ha(x_alignment)
    y_anchor = validate_box_positions.as_mpl_va(y_alignment)
    ## Matplotlib spells the box's padding `pad` inside its style string, so the house name
    ## is what is written here and the translation happens at the boundary
    if box_is_drawn and not box_is_faded:
        box_params = {
            "facecolor": box_color,
            "edgecolor": theme_params.foreground_color,
            "alpha": box_alpha,
            "boxstyle": f"{box_corner_style},pad={box_padding_em}",
        }
    else:
        box_params = None
    text = panel.text(
        x=x_pos_fraction,
        y=y_pos_fraction,
        s=label,
        ha=x_anchor.value,
        va=y_anchor.value,
        color=text_color,
        fontsize=text_size_pt,
        rotation=rotate_deg,
        transform=panel.transAxes,
        bbox=box_params,
    )
    if box_is_faded:
        _add_faded_text_box(
            panel=panel,
            text=text,
            color=box_color,
            alpha=box_alpha,
            padding_pt=box_padding_em * text_size_pt,
            edge_fade_pt=box_edge_fade_em * text_size_pt,
        )


def add_custom_legend(
    *,
    panel: manage_figure.Panel,
    artists: list[str | None],
    labels: list[str],
    colors: list[ColorType],
    marker_size_pt: float | None = None,
    markers_are_open: bool = False,
    line_width_pt: float | None = None,
    text_size_pt: float | None = None,
    text_color: ColorType | None = None,
    anchor_point_fraction: tuple[float, float] = (1.0, 1.0),
    anchor_at_corner: box_positions.Positions.PositionLike = box_positions.Positions.Corner.TopRight,
    frame_alpha: float = 0.0,
    num_legend_columns: int = 1,
    entry_col_gap_em: float | None = None,
    edge_gap_em: float | None = None,
    marker_first: bool = True,
    figure_params: style_figure.FigureParams | None = None,
) -> mpl_legend.Legend:
    """
    Add a custom legend to a panel, built from explicit style strings rather than plot handles.

    Each entry in `artists` is a marker (e.g. "o", "s"), a line style (e.g. "-", "--"), or
    `None` for an entry that is text alone, paired with the corresponding entry in `labels`
    and `colors`. Every entry carries a colour: it draws the swatch where there is one, and
    the label itself where there is not, so a legend can key shapes and colours separately.
    Markers are filled with their colour and edged in the foreground colour, or with
    `markers_are_open` drawn hollow and edged in their colour. A legend frame is drawn when
    `frame_alpha > 0`.

    Everything left unset is taken from the active style: the text size, the colours, the
    gap between columns, the gap between the legend and the panel edges at its anchor, and
    the marker and line sizes the data is drawn with, so a swatch matches what it stands
    for. How tightly the legend packs is left to Matplotlib to read
    from the rcParams the style sets, except that a legend whose swatches are all markers
    gets a swatch column as wide as one marker.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    text_size_params = figure_params.text_size_params
    artist_params = figure_params.artist_params
    theme_params = figure_params.theme_params
    if text_size_pt is None:
        text_size_pt = text_size_params.legend_size_pt
    if text_color is None:
        text_color = theme_params.foreground_color
    if marker_size_pt is None:
        marker_size_pt = artist_params.marker_size_pt
    if line_width_pt is None:
        line_width_pt = artist_params.line_width_pt
    if entry_col_gap_em is None:
        entry_col_gap_em = figure_params.legend_params.entry_col_gap_em
    if edge_gap_em is None:
        edge_gap_em = figure_params.legend_params.edge_gap_em
    ## validate parallel lists; an artist may be None, for an entry that is text alone
    validate_types.ensure_sequence(
        param=artists,
        param_name="artists",
        valid_seq_types=list,
        valid_elem_types=(str, type(None)),
    )
    validate_types.ensure_list_of_strings(
        param=labels,
        param_name="labels",
    )
    validate_types.ensure_sequence(
        param=colors,
        param_name="colors",
        valid_seq_types=list,
        valid_elem_types=(str, tuple),
    )
    if len(artists) != len(labels) or len(artists) != len(colors):
        raise ValueError("`artists`, `labels`, and `colors` must all have the same length.")
    ## validate frame opacity; frame is skipped when alpha is zero
    validate_types.ensure_in_bounds(
        param=frame_alpha,
        param_name="frame_alpha",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    ## validate anchor position in panel coordinates [0, 1]
    validate_types.ensure_tuple_of_numbers(
        param=anchor_point_fraction,
        param_name="anchor_point_fraction",
        seq_length=2,
    )
    validate_types.ensure_in_bounds(
        param=anchor_point_fraction[0],
        param_name="anchor_point_fraction[0]",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    validate_types.ensure_in_bounds(
        param=anchor_point_fraction[1],
        param_name="anchor_point_fraction[1]",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    anchor_at_corner = validate_box_positions.as_mpl_anchor(position=anchor_at_corner)
    ## build artist handles from style strings, and colour each label by whether its entry
    ## draws a swatch to carry the colour instead
    artists_to_draw = []
    label_colors: list[ColorType] = []
    for artist, color in zip(artists, colors):
        if artist is not None:
            label_color = text_color
        else:
            label_color = color
        label_colors.append(label_color)
        if artist is None:
            artist_to_draw = mpl_lines.Line2D(
                [0],
                [0],
                linestyle="",
                marker="",
            )
        elif (artist in _VALID_MARKERS) and markers_are_open:
            artist_to_draw = mpl_lines.Line2D(
                [0],
                [0],
                marker=artist,
                linewidth=0,
                markerfacecolor="none",
                markeredgecolor=color,
                markersize=marker_size_pt,
            )
        elif artist in _VALID_MARKERS:
            artist_to_draw = mpl_lines.Line2D(
                [0],
                [0],
                marker=artist,
                color=color,
                linewidth=0,
                markeredgecolor=theme_params.foreground_color,
                markersize=marker_size_pt,
            )
        elif artist in _VALID_LINES:
            artist_to_draw = mpl_lines.Line2D(
                [0],
                [0],
                linestyle=artist,
                color=color,
                linewidth=line_width_pt,
            )
        else:
            raise ValueError(
                f"artist `{artist}` is not a recognized marker or line style.\n"
                f"\t- valid markers: {_VALID_MARKERS}.\n"
                f"\t- valid line styles: {_VALID_LINES}.\n"
                "\t- use `None` for an entry that is text alone.",
            )
        artists_to_draw.append(artist_to_draw)
    ## Matplotlib holds the handle column open at its configured width whatever the handle
    ## draws, so close it when no entry has a swatch to put there, and narrow it to one
    ## marker (in units of the text size) when every swatch is a marker; None leaves both
    ## to the rcParams the style sets
    has_no_swatches = all(artist is None for artist in artists)
    has_only_marker_swatches = all((artist is None) or (artist in _VALID_MARKERS) for artist in artists)
    if has_no_swatches:
        handle_length = 0.0
        handle_gap = 0.0
    elif has_only_marker_swatches:
        handle_length = marker_size_pt / text_size_pt
        handle_gap = None
    else:
        handle_length = None
        handle_gap = None
    ## draw legend; use Legend directly so multiple legends can coexist on the same panel
    legend = mpl_legend.Legend(
        panel,
        handles=artists_to_draw,
        labels=labels,
        bbox_to_anchor=anchor_point_fraction,
        loc=anchor_at_corner.value,
        fontsize=text_size_pt,
        labelcolor=label_colors,
        frameon=(frame_alpha > 0.0),
        framealpha=frame_alpha,
        facecolor=theme_params.background_color,
        edgecolor=theme_params.foreground_color,
        ncol=num_legend_columns,
        columnspacing=entry_col_gap_em,
        borderaxespad=edge_gap_em,
        markerfirst=marker_first,
        handlelength=handle_length,
        handletextpad=handle_gap,
    )
    panel.add_artist(legend)
    return legend


def overlay_curve(
    *,
    panel: manage_figure.Panel,
    x_values: list[float] | numpy_typing.NDArray[typing.Any],
    y_values: list[float] | numpy_typing.NDArray[typing.Any],
    color: ColorType | None = None,
    linestyle: str = ":",
    linewidth_pt: float | None = None,
    label: str | None = None,
    alpha: float = 1.0,
    zorder: float = 1.0,
    figure_params: style_figure.FigureParams | None = None,
):
    """
    Overlay a 2D curve onto a panel without affecting its axis limits.

    `x_values` and `y_values` must be 1D and the same length, with at least two points.
    The colour and width default to the active style's.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    if color is None:
        color = figure_params.theme_params.foreground_color
    if linewidth_pt is None:
        linewidth_pt = figure_params.artist_params.line_width_pt
    ## validate line style
    validate_types.ensure_finite_scalar(
        param=linewidth_pt,
        param_name="linewidth_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=False,
    )
    validate_types.ensure_in_bounds(
        param=alpha,
        param_name="alpha",
        allow_none=False,
        min_value=0.0,
        max_value=1.0,
    )
    ## validate curve data
    x_array = validate_arrays.as_1d_float64_array(
        array_like=x_values,
        param_name="x_values",
    )
    y_array = validate_arrays.as_1d_float64_array(
        array_like=y_values,
        param_name="y_values",
    )
    validate_arrays.ensure_same_shape(
        array_a=x_array,
        array_b=y_array,
        param_name_a="x_values",
        param_name_b="y_values",
    )
    if x_array.size < 2:
        raise ValueError("need at least 2 points to plot a curve.")
    collection = mpl_collections.LineCollection(
        [numpy.column_stack((x_array, y_array))],
        colors=color,
        linestyles=linestyle,
        linewidths=linewidth_pt,
        alpha=alpha,
        zorder=zorder,
        label=label,
    )
    panel.add_collection(collection, autolim=False)


def add_shared_axis_label(
    *,
    panels: manage_figure.Panel | manage_figure.PanelGrid,
    label: str,
    side: box_positions.Positions.PositionLike = box_positions.Positions.Side.Left,
    gap_pt: float | None = None,
    text_size_pt: float | None = None,
    text_color: ColorType | None = None,
    figure_params: style_figure.FigureParams | None = None,
) -> None:
    """
    Add one axis label naming what several panels share, outside their own labels.

    Where it goes is not known when it is added, since it sits beyond tick labels that have
    yet to be drawn; the figure places it when it is fitted. `gap_pt` is the room left
    between it and those labels, defaulting to the gap the style leaves an axis label.
    """
    if figure_params is None:
        figure_params = style_figure.get_figure_params()
    if text_size_pt is None:
        text_size_pt = figure_params.text_size_params.axis_label_size_pt
    if text_color is None:
        text_color = figure_params.theme_params.foreground_color
    if gap_pt is None:
        gap_pt = figure_params.frame_params.axis_label_gap_pt
    validate_types.ensure_finite_float(
        param=gap_pt,
        param_name="gap_pt",
        allow_none=False,
        require_positive=True,
        allow_zero=True,
    )
    side = validate_box_positions.as_box_side(side=side)
    labelled_panels = manage_figure.as_panel_list(panels=panels)
    figure = manage_figure.get_figure(panels=labelled_panels)
    is_beside_panels = side in (
        box_positions.Positions.Side.Left,
        box_positions.Positions.Side.Right,
    )
    if is_beside_panels:
        rotate_deg = 90.0
    else:
        rotate_deg = 0.0
    text = figure.text(
        0.5,
        0.5,
        label,
        ha="center",
        va="center",
        rotation=rotate_deg,
        fontsize=text_size_pt,
        color=text_color,
    )
    manage_figure.register_shared_label(
        text=text,
        panels=labelled_panels,
        side=side,
        gap_pt=gap_pt,
    )


## } MODULE
