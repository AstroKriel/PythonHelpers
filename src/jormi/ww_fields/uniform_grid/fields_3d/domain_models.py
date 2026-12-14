## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, cast

## third-party
from numpy.typing import NDArray

## local
from jormi.ww_fields import _domain_models
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_types

##
## === 3D DOMAIN
##


@dataclass(frozen=True)
class UniformGridDomain_3D(_domain_models.UniformGridDomain):
    """
    Uniform 3D domain: `num_sdims == 3`.

    Fields
    ---
    - `periodicity`:
        Per-axis periodicity flags as (is_x0_periodic, is_x1_periodic, is_x2_periodic).

    - `resolution`:
        Number of cells along each axis as (num_x0_cells, num_x1_cells, num_x2_cells).

    - `domain_bounds`:
        Physical bounds as (x0_bounds, x1_bounds, x2_bounds).
    """

    num_sdims: int = field(
        default=3,
        init=False,
    )
    periodicity: tuple[bool, bool, bool]
    resolution: tuple[int, int, int]
    domain_bounds: tuple[
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
    ]

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()

    @cached_property
    def cell_widths(
        self,
    ) -> tuple[float, float, float]:
        return cast(
            tuple[float, float, float],
            super().cell_widths,
        )

    @cached_property
    def domain_lengths(
        self,
    ) -> tuple[float, float, float]:
        return cast(
            tuple[float, float, float],
            super().domain_lengths,
        )

    @cached_property
    def cell_centers(
        self,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        return cast(
            tuple[NDArray[Any], NDArray[Any], NDArray[Any]],
            super().cell_centers,
        )

    @cached_property
    def cell_volume(
        self,
    ) -> float:
        return float(super()._measure_per_cell)

    @cached_property
    def total_volume(
        self,
    ) -> float:
        return float(super()._total_measure)


##
## === TYPE VALIDATION
##


def ensure_3d_uniform_grid_domain(
    uniform_grid_domain_3d: UniformGridDomain_3D,
    *,
    param_name: str = "<uniform_grid_domain_3d>",
) -> None:
    validate_types.ensure_type(
        param=uniform_grid_domain_3d,
        param_name=param_name,
        valid_types=UniformGridDomain_3D,
    )


def ensure_3d_periodic_uniform_grid_domain(
    uniform_grid_domain_3d: UniformGridDomain_3D,
    *,
    param_name: str = "<uniform_grid_domain_3d>",
) -> None:
    """
    Ensure `uniform_grid_domain_3d` is a UniformGridDomain_3D that is periodic in all directions.

    Intended for FFT-based operations (e.g. Helmholtz decomposition) that assume
    fully periodic boundary conditions.
    """
    ensure_3d_uniform_grid_domain(
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        param_name=param_name,
    )
    if not all(uniform_grid_domain_3d.periodicity):
        raise ValueError(
            f"{param_name} must be periodic in all directions for this operation;"
            f" periodicity={uniform_grid_domain_3d.periodicity}.",
        )


## } MODULE
