## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import (
    Any,
    Literal,
    cast,
)

## third-party
import numpy

## local
from jormi.ww_validation import validate_types

##
## === FUNCTIONS
##


def sample_list(
    *,
    elems: list[Any],
    max_elems: int,
) -> list[Any]:
    """
    Return at most `max_elems` samples from `elems`, spread evenly across the list.

    The first and last elements are always included, except when `max_elems` is 1, which returns the
    first only. Gaps between samples differ by at most one element when the list can't be split evenly.
    """
    validate_types.ensure_sequence(
        param=elems,
        param_name="elems",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    validate_types.ensure_finite_int(
        param=max_elems,
        param_name="max_elems",
        allow_none=False,
        require_positive=True,
    )
    num_elems = len(elems)
    if num_elems == 0:
        raise ValueError("`elems` must be non-empty.")
    if max_elems == 1:
        return [elems[0]]
    elif num_elems <= max_elems:
        return elems
    else:
        index_stride = (num_elems - 1) / (max_elems - 1)
        indices_to_keep = [round(index * index_stride) for index in range(max_elems)]
        return [elems[elem_index] for elem_index in indices_to_keep]


def filter_out_nones(
    elems: list[Any],
) -> list[Any]:
    """Return a copy of `elems` with all `None` entries removed."""
    validate_types.ensure_sequence(
        param=elems,
        param_name="elems",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    return [elem for elem in elems if elem is not None]


def get_index_of_closest_value(
    *,
    values: list[Any],
    target: float,
) -> int:
    """Find the index of the closest value to a `target` value in a list."""
    validate_types.ensure_sequence(
        param=values,
        param_name="values",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
        valid_elem_types=validate_types.RuntimeTypes.Numerics.NumericLike,
    )
    validate_types.ensure_numeric(
        param=target,
        param_name="target",
        allow_none=False,
    )
    if len(values) == 0:
        raise ValueError("`values` must be non-empty.")
    value_array = numpy.asarray(values)
    if target == numpy.inf:
        return int(
            numpy.nanargmax(
                value_array,
            ),
        )
    elif target == -numpy.inf:
        return int(
            numpy.nanargmin(
                value_array,
            ),
        )
    else:
        return int(
            numpy.nanargmin(
                numpy.abs(
                    value_array - target,
                ),
            ),
        )


def get_index_of_first_crossing(
    *,
    values: list[float],
    target: float,
    direction: Literal["rising", "falling"] | None = None,
) -> int | numpy.integer | None:
    """
    Return the index of the first interval where the list crosses `target`.

    Parameters
    ----------
    values:
        1D list of numeric values.
    target:
        Threshold value to detect crossings of.
    direction:
        "rising"  -> only crossings where value increases through target
        "falling" -> only crossings where value decreases through target
        None      -> either direction
    """
    validate_types.ensure_sequence(
        param=values,
        param_name="values",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
        valid_elem_types=validate_types.RuntimeTypes.Numerics.NumericLike,
    )
    validate_types.ensure_numeric(
        param=target,
        param_name="target",
        allow_none=False,
    )
    value_array = numpy.asarray(values)
    if value_array.size == 0:
        raise ValueError("`values` must be non-empty.")
    min_value = numpy.min(value_array)
    max_value = numpy.max(value_array)
    if not (min_value <= target <= max_value):
        raise ValueError(
            f"`target` ({target:.2f}) is outside the range of the input values:"
            f" [{min_value:.2f}, {max_value:.2f}].",
        )
    valid_directions = ["rising", "falling", None]
    if direction not in valid_directions:
        valid_string = format_list_as_quoted_string(valid_directions)
        raise ValueError(
            f"`direction` must be one of {valid_string}, got {direction!r}.",
        )
    ## handle endpoints exactly
    if target == min_value:
        return numpy.argmin(value_array)
    elif target == max_value:
        return numpy.argmax(value_array)
    else:
        ## scan for first crossing interval
        for value_index in range(len(value_array) - 1):
            value_left = value_array[value_index]
            value_right = value_array[value_index + 1]
            crossed_rising = (value_left < target <= value_right)
            crossed_falling = (value_right < target <= value_left)
            if (direction == "rising") and crossed_rising:
                return value_index
            elif (direction == "falling") and crossed_falling:
                return value_index
            elif (direction is None) and (crossed_rising or crossed_falling):
                return value_index
        return None


def format_list_as_string(
    *,
    elems: list[Any],
    wrap_in_quotes: bool = False,
    conjunction: str = "",
) -> str:
    """Convert a (possibly nested) list into a human-readable, comma-separated string."""
    validate_types.ensure_sequence(
        param=elems,
        param_name="elems",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    validate_types.ensure_string(
        param=conjunction,
        param_name="conjunction",
        allow_none=False,
    )
    validate_types.ensure_bool(
        param=wrap_in_quotes,
        param_name="wrap_in_quotes",
        allow_none=False,
    )
    elems = flatten_list(elems)
    if len(elems) == 0:
        return ""
    else:
        if wrap_in_quotes:
            elems = [f"`{elem}`" for elem in elems]
        else:
            elems = [str(elem) for elem in elems]
        conjunction = conjunction.strip()
        if conjunction == "":
            return ", ".join(elems)
        elif len(elems) == 2:
            return f"{elems[0]} {conjunction} {elems[1]}"
        else:
            return ", ".join(elems[:-1]) + f" {conjunction} {elems[-1]}"


def format_list_as_quoted_string(
    elems: list[Any],
) -> str:
    """Return a comma-separated string of elements wrapped in backticks."""
    return format_list_as_string(
        elems=elems,
        wrap_in_quotes=True,
        conjunction="",
    )


def get_preview_string(
    *,
    elems: list[Any],
    preview_length: int = 5,
    wrap_in_quotes: bool = False,
) -> str:
    """Return a short preview string of the first few elements."""
    validate_types.ensure_sequence(
        param=elems,
        param_name="elems",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    validate_types.ensure_finite_int(
        param=preview_length,
        param_name="preview_length",
        allow_none=False,
        require_positive=True,
    )
    validate_types.ensure_bool(
        param=wrap_in_quotes,
        param_name="wrap_in_quotes",
        allow_none=False,
    )
    elems_preview = format_list_as_string(
        elems=elems[:preview_length],
        wrap_in_quotes=wrap_in_quotes,
        conjunction="",
    )
    if len(elems) > preview_length:
        return elems_preview + "..."
    else:
        return elems_preview


def get_intersect_of_lists(
    *,
    list_a: list[Any],
    list_b: list[Any],
    sort_values: bool = False,
) -> list[Any]:
    """Find the intersection of two lists (optionally sorted)."""
    validate_types.ensure_sequence(
        param=list_a,
        param_name="list_a",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    validate_types.ensure_sequence(
        param=list_b,
        param_name="list_b",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    validate_types.ensure_bool(
        param=sort_values,
        param_name="sort_values",
        allow_none=False,
    )
    if (len(list_a) == 0) or (len(list_b) == 0):
        return []
    else:
        set_intersect = set(list_a) & set(list_b)
        if sort_values:
            return sorted(set_intersect)
        else:
            return list(set_intersect)


def get_union_of_lists(
    *,
    list_a: list[Any],
    list_b: list[Any],
    sort_values: bool = False,
) -> list[Any]:
    """Find the union of two lists (optionally sorted)."""
    validate_types.ensure_sequence(
        param=list_a,
        param_name="list_a",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    validate_types.ensure_sequence(
        param=list_b,
        param_name="list_b",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    validate_types.ensure_bool(
        param=sort_values,
        param_name="sort_values",
        allow_none=False,
    )
    set_union = set(list_a) | set(list_b)
    if sort_values:
        return sorted(set_union)
    else:
        return list(set_union)


def flatten_list(
    elems: list[Any],
) -> list[Any]:
    """Flatten a nested list into a single list."""
    validate_types.ensure_sequence(
        param=elems,
        param_name="elems",
        valid_seq_types=validate_types.RuntimeTypes.Sequences.ListLike,
    )
    flat_elems: list[Any] = []
    for elem in elems:
        if isinstance(elem, list):
            flat_elems.extend(
                flatten_list(
                    cast(
                        list[Any],
                        elem,
                    ),
                ),
            )
        else:
            flat_elems.append(elem)
    return flat_elems


## } MODULE
