## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## local
from jormi.ww_validation import validate_types

##
## === BOUNDS
##


@dataclass(frozen=True)
class Bounds:
    lower: float
    upper: float

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_float(
            param=self.lower,
            param_name="lower",
        )
        validate_types.ensure_finite_float(
            param=self.upper,
            param_name="upper",
        )


@dataclass(frozen=True)
class IncreasingBounds(Bounds):
    """`Bounds` where `lower <= upper`."""

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()
        if not (self.lower <= self.upper):
            raise ValueError(f"`lower` must not exceed `upper`; got `lower={self.lower}` and `upper={self.upper}`.")


@dataclass(frozen=True)
class StrictlyIncreasingBounds(IncreasingBounds):
    """`IncreasingBounds` where `lower < upper`."""

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()
        if not (self.lower < self.upper):
            raise ValueError(f"`lower` must be less than `upper`; got `lower={self.lower}` and `upper={self.upper}`.")


## } MODULE
