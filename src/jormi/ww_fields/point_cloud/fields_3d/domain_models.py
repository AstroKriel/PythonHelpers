## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass, field

## local
from jormi.ww_fields import _domain_models
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_types

##
## === 3D DOMAIN
##


@dataclass(frozen=True)
class PointCloudDomain_3D(_domain_models.PointCloudDomain):
    """
    Point-cloud 3D domain: `num_sdims == 3`.

    Fields
    ---
    - `periodicity`:
        Per-axis periodicity flags as (is_x0_periodic, is_x1_periodic, is_x2_periodic).

    - `domain_bounds`:
        Physical bounds as (x0_bounds, x1_bounds, x2_bounds).

    - `positions`:
        Cell or particle positions; shape (3, num_cells).

    - `volumes`:
        Per-cell volume; shape (num_cells,); `None` if not available.
    """

    num_sdims: int = field(
        default=3,
        init=False,
    )
    periodicity: tuple[bool, bool, bool]
    domain_bounds: tuple[
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
        bounds_types.StrictlyIncreasingBounds,
    ]


##
## === TYPE VALIDATION
##


def ensure_3d_point_cloud_domain(
    point_cloud_domain_3d: PointCloudDomain_3D,
    *,
    param_name: str = "<point_cloud_domain_3d>",
) -> None:
    validate_types.ensure_type(
        param=point_cloud_domain_3d,
        param_name=param_name,
        valid_types=PointCloudDomain_3D,
    )


## } MODULE
