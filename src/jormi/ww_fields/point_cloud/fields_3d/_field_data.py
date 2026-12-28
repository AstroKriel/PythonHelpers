## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
from numpy.typing import NDArray

## personal
from heimdall import validate_types

## local
from jormi.ww_fields import _field_data

##
## === POINT-CLOUD SCALAR / VECTOR / RANK-2 TENSOR NDARRAY
##


@dataclass(
    frozen=True,
    init=False,
)
class ScalarFieldData_PointCloud(_field_data.FieldData):
    """Point-cloud scalar field data: ndarray of shape (num_cells,)."""

    def __init__(
        self,
        *,
        farray: NDArray[Any],
        param_name: str = "<sdata_pointcloud>",
    ) -> None:
        super().__init__(
            farray=farray,
            num_ranks=0,
            num_comps=1,
            num_sdims=1,
            param_name=param_name,
        )


@dataclass(
    frozen=True,
    init=False,
)
class VectorFieldData_PointCloud(_field_data.FieldData):
    """Point-cloud vector field data: ndarray of shape (3, num_cells)."""

    def __init__(
        self,
        *,
        farray: NDArray[Any],
        param_name: str = "<vdata_pointcloud>",
    ) -> None:
        super().__init__(
            farray=farray,
            num_ranks=1,
            num_comps=3,
            num_sdims=1,
            param_name=param_name,
        )


@dataclass(
    frozen=True,
    init=False,
)
class Rank2TensorData_PointCloud(_field_data.FieldData):
    """Point-cloud rank-2 tensor data: ndarray of shape (3, 3, num_cells)."""

    def __init__(
        self,
        *,
        farray: NDArray[Any],
        param_name: str = "<r2tdata_pointcloud>",
    ) -> None:
        super().__init__(
            farray=farray,
            num_ranks=2,
            num_comps=9,
            num_sdims=1,
            param_name=param_name,
        )


##
## === POINT-CLOUD FIELD DATA VALIDATION
##


def ensure_pointcloud_sdata(
    sdata_pointcloud: ScalarFieldData_PointCloud,
    *,
    param_name: str = "<sdata_pointcloud>",
) -> None:
    """Ensure `sdata_pointcloud` is ScalarFieldData_PointCloud with point-cloud scalar layout."""
    validate_types.ensure_type(
        param=sdata_pointcloud,
        param_name=param_name,
        valid_types=ScalarFieldData_PointCloud,
    )
    _field_data.ensure_fdata_metadata(
        fdata=sdata_pointcloud,
        num_comps=1,
        num_sdims=1,
        num_ranks=0,
        param_name=param_name,
    )


def ensure_pointcloud_vdata(
    vdata_pointcloud: VectorFieldData_PointCloud,
    *,
    param_name: str = "<vdata_pointcloud>",
) -> None:
    """Ensure `vdata_pointcloud` is VectorFieldData_PointCloud with 3 components."""
    validate_types.ensure_type(
        param=vdata_pointcloud,
        param_name=param_name,
        valid_types=VectorFieldData_PointCloud,
    )
    _field_data.ensure_fdata_metadata(
        fdata=vdata_pointcloud,
        num_comps=3,
        num_sdims=1,
        num_ranks=1,
        param_name=param_name,
    )


def ensure_pointcloud_r2tdata(
    r2tdata_pointcloud: Rank2TensorData_PointCloud,
    *,
    param_name: str = "<r2tdata_pointcloud>",
) -> None:
    """Ensure `r2tdata_pointcloud` is Rank2TensorData_PointCloud with 3x3 components."""
    validate_types.ensure_type(
        param=r2tdata_pointcloud,
        param_name=param_name,
        valid_types=Rank2TensorData_PointCloud,
    )
    _field_data.ensure_fdata_metadata(
        fdata=r2tdata_pointcloud,
        num_comps=9,
        num_sdims=1,
        num_ranks=2,
        param_name=param_name,
    )


##
## === POINT-CLOUD NDARRAY NORMALISERS
##


def extract_pointcloud_sarray_from_sdata(
    sdata_pointcloud: ScalarFieldData_PointCloud,
    *,
    param_name: str = "<sdata_pointcloud>",
) -> NDArray[Any]:
    """Normalise `sdata_pointcloud` to a point-cloud scalar ndarray and validate its structure."""
    ensure_pointcloud_sdata(
        sdata_pointcloud=sdata_pointcloud,
        param_name=param_name,
    )
    return sdata_pointcloud.farray


def extract_pointcloud_varray_from_vdata(
    vdata_pointcloud: VectorFieldData_PointCloud,
    *,
    param_name: str = "<vdata_pointcloud>",
) -> NDArray[Any]:
    """Normalise `vdata_pointcloud` to a point-cloud vector ndarray and validate its structure."""
    ensure_pointcloud_vdata(
        vdata_pointcloud=vdata_pointcloud,
        param_name=param_name,
    )
    return vdata_pointcloud.farray


def extract_pointcloud_r2tarray_from_r2tdata(
    r2tdata_pointcloud: Rank2TensorData_PointCloud,
    *,
    param_name: str = "<r2tdata_pointcloud>",
) -> NDArray[Any]:
    """Normalise `r2tdata_pointcloud` to a point-cloud rank-2 tensor ndarray and validate its structure."""
    ensure_pointcloud_r2tdata(
        r2tdata_pointcloud=r2tdata_pointcloud,
        param_name=param_name,
    )
    return r2tdata_pointcloud.farray


## } MODULE
