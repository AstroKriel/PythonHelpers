## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import copy

from typing import Any, cast

## personal
from heimdall import validate_types

## local
from jormi.ww_fns import fn_decorators

##
## === FUNCTIONS
##


@fn_decorators.warn_if_fn_result_is_unused
def merge_dicts(
    *,
    dict_a: dict[Any, Any],
    dict_b: dict[Any, Any],
) -> dict[Any, Any]:
    """Recursively merge two dictionaries (`dict_b` will be prefered)."""
    validate_types.ensure_type(
        param=dict_a,
        valid_types=dict,
    )
    validate_types.ensure_type(
        param=dict_b,
        valid_types=dict,
    )
    merged_dict = dict_a.copy()
    for key, value in dict_b.items():
        if key in merged_dict:
            ## both elements are dictionaries: merge them recursively
            if isinstance(merged_dict[key], dict) and isinstance(value, dict):
                merged_dict[key] = merge_dicts(
                    dict_a=merged_dict[key],
                    dict_b=value,
                )
            ## both elements are lists: concatenate them
            elif isinstance(merged_dict[key], list) and isinstance(value, list):
                merged_dict[key] = merged_dict[key] + value
            ## both elements are sets: get union of them
            elif isinstance(merged_dict[key], set) and isinstance(value, set):
                merged_dict[key] = merged_dict[key] | value
            ## other types, deepcopy to avoid modifying original dict_a
            elif isinstance(value, (dict, list, set)):
                merged_dict[key] = copy.deepcopy(
                    cast(
                        Any,
                        value,
                    ),
                )
            ## replace directly
            else:
                merged_dict[key] = value
        else:
            merged_dict[key] = value
    return merged_dict


def check_dicts_differ(
    *,
    dict_a: dict[Any, Any],
    dict_b: dict[Any, Any],
) -> bool:
    """Return `True` if `dict_a` and `dict_b` differ in any key or value."""
    ## check that the dictionaries have the same number of keys
    if len(dict_a) != len(dict_b):
        return True
    else:
        ## check if any key in dict_b is not in dict_a or if their values are different
        for key, value in dict_b.items():
            if (key not in dict_a) or (value != dict_a[key]):
                return True
        ## otherwise the dictionaries are the same
        return False


## } MODULE
