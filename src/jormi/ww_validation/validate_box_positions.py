## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import cast

## personal
from heimdall import validate_enums

## local
from jormi.ww_types import box_positions
from jormi.ww_types.box_positions import _AlignLike, _AnchorLike

##
## === RUNTIME TYPES
## derived from `box_positions.Positions` for isinstance-based validation inside `ensure_*`/`as_*`.
##


class RuntimeTypes:
    """Runtime type tuples derived from `Positions` for `isinstance`-based validation."""

    class Box:
        """Runtime types for box geometry position enums."""

        Center = validate_enums.as_enum_type_tuple(box_positions.Positions.Center)
        Corner = validate_enums.as_enum_type_tuple(box_positions.Positions.Corner)
        Edge = validate_enums.as_enum_type_tuple(box_positions.Positions.Edge)
        Side = validate_enums.as_enum_type_tuple(box_positions.Positions.Side)

    class MPL:
        """Runtime types for matplotlib anchor and alignment position enums."""

        AnchorLike = validate_enums.as_enum_type_tuple(type_hint=box_positions._AnchorLike)
        AlignLike = validate_enums.as_enum_type_tuple(type_hint=box_positions._AlignLike)


##
## === BOX RULES
##


def ensure_box_corner(
    corner: box_positions.Positions.PositionLike,
    *,
    param_name: str = "<param>",
) -> None:
    """Ensure `corner` is a valid box corner position."""
    validate_enums.ensure_valid_member(
        member=corner,
        valid_enums=RuntimeTypes.Box.Corner,
        param_name=param_name,
    )


def ensure_box_edge(
    edge: box_positions.Positions.PositionLike,
    *,
    param_name: str = "<param>",
) -> None:
    """Ensure `edge` is a valid box edge position."""
    validate_enums.ensure_valid_member(
        member=edge,
        valid_enums=RuntimeTypes.Box.Edge,
        param_name=param_name,
    )


def ensure_box_center(
    center: box_positions.Positions.PositionLike,
    *,
    param_name: str = "<param>",
) -> None:
    """Ensure `center` is a valid box center position."""
    validate_enums.ensure_valid_member(
        member=center,
        valid_enums=RuntimeTypes.Box.Center,
        param_name=param_name,
    )


def ensure_box_side(
    side: box_positions.Positions.PositionLike,
    *,
    param_name: str = "<param>",
) -> None:
    """Ensure `side` is a valid box side position."""
    validate_enums.ensure_valid_member(
        member=side,
        valid_enums=RuntimeTypes.Box.Side,
        param_name=param_name,
    )


def as_box_corner(
    corner: box_positions.Positions.PositionLike,
) -> box_positions.Positions.Corner:
    """Resolve `corner` to a `Positions.Corner` enum member."""
    resolved_corner = validate_enums.as_valid_member(
        member=corner,
        valid_enums=RuntimeTypes.Box.Corner,
        param_name="corner",
    )
    return cast(box_positions.Positions.Corner, resolved_corner)


def as_box_edge(
    edge: box_positions.Positions.PositionLike,
) -> box_positions.Positions.Edge:
    """Resolve `edge` to a `Positions.Edge` enum member."""
    resolved_edge = validate_enums.as_valid_member(
        member=edge,
        valid_enums=RuntimeTypes.Box.Edge,
        param_name="edge",
    )
    return cast(box_positions.Positions.Edge, resolved_edge)


def as_box_center(
    center: box_positions.Positions.PositionLike,
) -> box_positions.Positions.Center:
    """Resolve `center` to a `Positions.Center` enum member."""
    resolved_center = validate_enums.as_valid_member(
        member=center,
        valid_enums=RuntimeTypes.Box.Center,
        param_name="center",
    )
    return cast(box_positions.Positions.Center, resolved_center)


def as_box_side(
    side: box_positions.Positions.PositionLike,
) -> box_positions.Positions.Side:
    """Resolve `side` to a `Positions.Side` enum member."""
    resolved_side = validate_enums.as_valid_member(
        member=side,
        valid_enums=RuntimeTypes.Box.Side,
        param_name="side",
    )
    return cast(box_positions.Positions.Side, resolved_side)


##
## === MATPLOTLIB RULES
##

_MPL_HA_MEMBERS: tuple[_AlignLike, ...] = (
    box_positions.Positions.Side.Left,
    box_positions.Positions.Side.Right,
    box_positions.Positions.Center.Center,
)
_MPL_VA_MEMBERS: tuple[_AlignLike, ...] = (
    box_positions.Positions.Side.Top,
    box_positions.Positions.Side.Bottom,
    box_positions.Positions.Center.Center,
)


def ensure_mpl_anchor(
    position: box_positions.Positions.PositionLike,
    *,
    param_name: str = "<param>",
) -> None:
    """Ensure `position` is valid for mpl-loc placement."""
    validate_enums.ensure_valid_member(
        member=position,
        valid_enums=RuntimeTypes.MPL.AnchorLike,
        param_name=param_name,
    )


def ensure_mpl_ha(
    ha: box_positions.Positions.PositionLike,
    *,
    param_name: str = "<param>",
) -> None:
    """Ensure `ha` is valid for mpl-ha."""
    validate_enums.ensure_member_in(
        member=ha,
        valid_members=_MPL_HA_MEMBERS,
        param_name=param_name,
    )


def ensure_mpl_va(
    va: box_positions.Positions.PositionLike,
    *,
    param_name: str = "<param>",
) -> None:
    """Ensure `va` is valid for mpl-va."""
    validate_enums.ensure_member_in(
        member=va,
        valid_members=_MPL_VA_MEMBERS,
        param_name=param_name,
    )


def as_mpl_anchor(
    position: box_positions.Positions.PositionLike,
) -> _AnchorLike:
    """Resolve `position` to an anchor enum member for mpl-loc placement."""
    resolved_position = validate_enums.as_valid_member(
        member=position,
        valid_enums=RuntimeTypes.MPL.AnchorLike,
        param_name="position",
    )
    return cast(_AnchorLike, resolved_position)


def as_mpl_ha(
    ha: box_positions.Positions.PositionLike,
) -> _AlignLike:
    """Resolve `ha` to an enum member valid for mpl-ha."""
    resolved_ha = validate_enums.as_member_in(
        member=ha,
        valid_members=_MPL_HA_MEMBERS,
        param_name="ha",
    )
    return cast(_AlignLike, resolved_ha)


def as_mpl_va(
    va: box_positions.Positions.PositionLike,
) -> _AlignLike:
    """Resolve `va` to an enum member valid for mpl-va."""
    resolved_va = validate_enums.as_member_in(
        member=va,
        valid_members=_MPL_VA_MEMBERS,
        param_name="va",
    )
    return cast(_AlignLike, resolved_va)


## } MODULE
