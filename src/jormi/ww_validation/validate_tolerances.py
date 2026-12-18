## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import cast

## local
from jormi.ww_validation import validate_types

##
## === TOLERANCE
##


@dataclass(frozen=True)
class Tolerance:
    absolute: float = 0.0
    relative: float = 0.0

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_float(
            param=self.absolute,
            param_name="absolute",
            allow_none=False,
            require_positive=True,
            allow_zero=True,
        )
        validate_types.ensure_finite_float(
            param=self.relative,
            param_name="relative",
            allow_none=False,
            require_positive=True,
            allow_zero=True,
        )

    def get_allowed_difference(
        self,
        *,
        reference_value: float,
    ) -> float:
        return self.absolute + self.relative * abs(reference_value)


##
## === CONSTANTS
##

DEFAULT_TOLERANCE: Tolerance = Tolerance(
    absolute=1e-12,
    relative=1e-6,
)

## values whose spread is within this tolerance count as one value
DEFAULT_VALUE_TOLERANCE: Tolerance = Tolerance(relative=1e-12)

##
## === CLOSENESS CHECKS
##


def ensure_close_to(
    param: object,
    *,
    target_value: float,
    param_name: str = "<param>",
    tolerance: Tolerance = DEFAULT_TOLERANCE,
) -> None:
    """Ensure `param` is a finite scalar within the difference `tolerance` allows around `target_value`."""
    validate_types.ensure_type(
        param=tolerance,
        valid_types=Tolerance,
        param_name="tolerance",
    )
    validate_types.ensure_finite_float(
        param=target_value,
        param_name="target_value",
        allow_none=False,
    )
    validate_types.ensure_finite_scalar(
        param=param,
        param_name=param_name,
        allow_none=False,
    )
    _param_f = cast(float, param)
    allowed_difference = tolerance.get_allowed_difference(reference_value=target_value)
    if not (abs(float(_param_f) - target_value) <= allowed_difference):
        raise ValueError(
            f"`{param_name}` must be within {allowed_difference} of {target_value}; got `{param}`.",
        )


## } MODULE
