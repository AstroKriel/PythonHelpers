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

## personal
from heimdall import bounds_types, validate_types

## local
from jormi.ww_fields import _domain_models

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
## === PART OF A 3D DOMAIN
##


@dataclass(frozen=True)
class Subdomain_3D(UniformGridDomain_3D):
    """
    A box of cells cut out of a larger `UniformGridDomain_3D`, such as the part that one process holds.

    It is itself a domain, so fields can be sampled on it: `resolution`, `domain_bounds`, and `periodicity`
    describe the cut-out, and are worked out from the two fields below. An axis stays periodic only if the
    subdomain spans all of it.

    > **Note:** derivative operators wrap around at the edges of the arrays they are given, so on a subdomain the
    > values next to a cut are wrong.

    Fields
    ---
    - `full_domain`:
        The domain that the cells are cut out of.

    - `cell_range`:
        Which cells of `full_domain` are held along each axis; indexes an array sampled on it.
    """

    periodicity: tuple[bool, bool, bool] = field(init=False)
    resolution: tuple[int, int, int] = field(init=False)
    domain_bounds: tuple[
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
    ] = field(init=False)
    full_domain: UniformGridDomain_3D
    ## slices cannot be hashed before python 3.12; the bounds and resolution already tell subdomains apart
    cell_range: tuple[slice, slice, slice] = field(hash=False)

    def __post_init__(
        self,
    ) -> None:
        self._ensure_full_domain()
        self._ensure_cell_range()
        ## the dataclass is frozen, so derived fields have to be set through `object`
        object.__setattr__(
            self,
            "resolution",
            tuple(_axis_range.stop - _axis_range.start for _axis_range in self.cell_range),
        )
        object.__setattr__(
            self,
            "periodicity",
            tuple(
                _is_periodic and (_num_cells == _num_full_cells)
                for _is_periodic, _num_cells, _num_full_cells in zip(
                    self.full_domain.periodicity,
                    self.resolution,
                    self.full_domain.resolution,
                    strict=True,
                )
            ),
        )
        object.__setattr__(
            self,
            "domain_bounds",
            tuple(self._compute_axis_bounds(axis_index=_axis_index) for _axis_index in range(3)),
        )
        super().__post_init__()

    def _ensure_full_domain(
        self,
    ) -> None:
        ensure_3d_uniform_grid_domain(
            uniform_grid_domain_3d=self.full_domain,
            param_name="<full_domain>",
        )
        if isinstance(self.full_domain, Subdomain_3D):
            raise ValueError("`<full_domain>` must be a whole domain; got a subdomain.")

    def _ensure_cell_range(
        self,
    ) -> None:
        validate_types.ensure_sequence(
            param=self.cell_range,
            param_name="<cell_range>",
            seq_length=3,
            valid_seq_types=validate_types.RuntimeTypes.Sequences.TupleLike,
            valid_elem_types=slice,
        )
        for axis_index, (axis_range, num_full_cells) in enumerate(zip(
                self.cell_range,
                self.full_domain.resolution,
                strict=True,
        ), ):
            axis_label = self._get_axis_label(axis_index=axis_index)
            if (axis_range.start is None) or (axis_range.stop is None) or (axis_range.step not in (None, 1)):
                raise ValueError(
                    f"`<cell_range>[{axis_label}]` must have a start and a stop, and no step; got {axis_range}.",
                )
            if not (0 <= axis_range.start < axis_range.stop <= num_full_cells):
                raise ValueError(
                    f"`<cell_range>[{axis_label}]` must hold at least one of the {num_full_cells} cells of"
                    f" `<full_domain>`, and none outside it; got {axis_range}.",
                )

    def _compute_axis_bounds(
        self,
        *,
        axis_index: int,
    ) -> bounds_types.StrictlyIncreasingBounds:
        axis_range = self.cell_range[axis_index]
        full_bounds = self.full_domain.domain_bounds[axis_index]
        cell_width = self.full_domain.cell_widths[axis_index]
        lower = full_bounds.lower + axis_range.start * cell_width
        upper = full_bounds.lower + axis_range.stop * cell_width
        ## keep the exact edge of the full domain, which the sum above can miss by rounding
        if axis_range.stop == self.full_domain.resolution[axis_index]:
            upper = full_bounds.upper
        return bounds_types.StrictlyIncreasingBounds(
            lower=lower,
            upper=upper,
        )

    @cached_property
    def cell_widths(
        self,
    ) -> tuple[float, float, float]:
        return self.full_domain.cell_widths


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
