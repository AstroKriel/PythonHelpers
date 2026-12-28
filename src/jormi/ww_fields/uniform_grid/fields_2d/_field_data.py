## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## personal
from heimdall import validate_types

## local
from jormi.ww_arrays.farray_algebra import farray_types
from jormi.ww_fields import _field_data

##
## === 2D SCALAR / VECTOR NDARRAY
##


@dataclass(
    frozen=True,
    init=False,
)
class ScalarFieldData_2D(_field_data.FieldData):
    """2D scalar field data: ndarray of shape (num_x0_cells, num_x1_cells)."""

    def __init__(
        self,
        *,
        farray: farray_types.FieldArray,
        param_name: str = "<sdata_2d>",
    ) -> None:
        super().__init__(
            farray=farray,
            num_ranks=0,
            num_comps=1,
            num_sdims=2,
            param_name=param_name,
        )


@dataclass(
    frozen=True,
    init=False,
)
class VectorFieldData_2D(_field_data.FieldData):
    """2D vector field data: ndarray of shape (2, num_x0_cells, num_x1_cells)."""

    def __init__(
        self,
        *,
        farray: farray_types.FieldArray,
        param_name: str = "<vdata_2d>",
    ) -> None:
        super().__init__(
            farray=farray,
            num_ranks=1,
            num_comps=2,
            num_sdims=2,
            param_name=param_name,
        )


##
## === 2D FIELD DATA VALIDATION
##


def ensure_2d_sdata(
    sdata_2d: ScalarFieldData_2D,
    *,
    param_name: str = "<sdata_2d>",
) -> None:
    """Ensure `sdata_2d` is ScalarFieldData_2D with 2D scalar layout."""
    validate_types.ensure_type(
        param=sdata_2d,
        param_name=param_name,
        valid_types=ScalarFieldData_2D,
    )
    _field_data.ensure_fdata_metadata(
        fdata=sdata_2d,
        num_comps=1,
        num_sdims=2,
        num_ranks=0,
        param_name=param_name,
    )


def ensure_2d_vdata(
    vdata_2d: VectorFieldData_2D,
    *,
    param_name: str = "<vdata_2d>",
) -> None:
    """Ensure `vdata_2d` is VectorFieldData_2D with 2 components in 2D."""
    validate_types.ensure_type(
        param=vdata_2d,
        param_name=param_name,
        valid_types=VectorFieldData_2D,
    )
    _field_data.ensure_fdata_metadata(
        fdata=vdata_2d,
        num_comps=2,
        num_sdims=2,
        num_ranks=1,
        param_name=param_name,
    )


## } MODULE
