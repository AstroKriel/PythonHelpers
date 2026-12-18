## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any, Self

## third-party
from numpy.typing import NDArray

## local
from jormi.ww_arrays.farray_algebra import farray_types
from jormi.ww_fields import _field_models, cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import _field_data, domain_models
from jormi.ww_plots import latex_labels
from jormi.ww_validation import validate_tolerances, validate_types

##
## === 3D FIELD TYPES
##


@dataclass(frozen=True)
class ScalarField_3D(_field_models.Field):
    """3D scalar field: num_ranks=0, num_comps=1, num_sdims=3."""

    fdata: _field_data.ScalarFieldData_3D
    domain: domain_models.UniformGridDomain_3D

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()
        _field_data.ensure_3d_sdata(
            sdata_3d=self.fdata,
            param_name="<sfield_3d.fdata>",
        )

    @classmethod
    def from_3d_sarray(
        cls,
        *,
        sarray_3d: NDArray[Any],
        uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
        field_name: str,
        latex_label: str,
        sim_time: float | None = None,
    ) -> "ScalarField_3D":
        """Construct a 3D scalar field directly from a (num_x0_cells, num_x1_cells, num_x2_cells) ndarray and a 3D UniformGridDomain."""
        return cls._from_farray(
            farray=sarray_3d,
            domain=uniform_grid_domain_3d,
            field_name=field_name,
            latex_label=latex_label,
            sim_time=sim_time,
            fdata_fn=_field_data.ScalarFieldData_3D,
            fdata_param_name="<sarray_3d>",
        )


@dataclass(frozen=True)
class VectorField_3D(_field_models.Field):
    """3D vector field: num_ranks=1, num_comps=3, num_sdims=3."""

    fdata: _field_data.VectorFieldData_3D
    domain: domain_models.UniformGridDomain_3D
    comp_axes: cartesian_axes.AxisTuple_3D = cartesian_axes.DEFAULT_3D_AXES_ORDER

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()
        _field_data.ensure_3d_vdata(
            vdata_3d=self.fdata,
            param_name="<vfield_3d.fdata>",
        )
        self._ensure_default_comp_axes()

    def _ensure_default_comp_axes(
        self,
    ) -> None:
        validate_types.ensure_type(
            param=self.comp_axes,
            param_name="<comp_axes>",
            valid_types=tuple,
        )
        if self.comp_axes != cartesian_axes.DEFAULT_3D_AXES_ORDER:
            raise ValueError(
                "`<comp_axes>` must equal cartesian_axes.DEFAULT_3D_AXES_ORDER:"
                f" got {self.comp_axes!r}.",
            )

    @classmethod
    def from_3d_varray(
        cls,
        *,
        varray_3d: NDArray[Any],
        uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
        field_name: str,
        latex_label: str,
        sim_time: float | None = None,
    ) -> "VectorField_3D":
        """Construct a 3D vector field directly from a (3, num_x0_cells, num_x1_cells, num_x2_cells) ndarray and a 3D UniformGridDomain."""
        return cls._from_farray(
            farray=varray_3d,
            domain=uniform_grid_domain_3d,
            field_name=field_name,
            latex_label=latex_label,
            sim_time=sim_time,
            fdata_fn=_field_data.VectorFieldData_3D,
            fdata_param_name="<varray_3d>",
        )

    def extract_vcomp_3d_sarray(
        self,
        *,
        comp_axis: cartesian_axes.AxisLike_3D,
    ) -> NDArray[Any]:
        """Return a (num_x0_cells, num_x1_cells, num_x2_cells) view of the requested component."""
        comp_index = cartesian_axes.get_axis_index(comp_axis)
        varray_3d = extract_3d_varray(
            vfield_3d=self,
            param_name="<vfield_3d>",
        )
        return varray_3d[comp_index, ...]


@dataclass(frozen=True)
class UnitVectorField_3D(VectorField_3D):
    """3D vector field with unit-magnitude vectors at each cell."""

    tolerance: validate_tolerances.Tolerance = validate_tolerances.DEFAULT_TOLERANCE

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()
        self._ensure_unit_magnitude()

    def _ensure_unit_magnitude(
        self,
    ) -> None:
        varray_3d = extract_3d_varray(
            vfield_3d=self,
            param_name="<uvfield_3d>",
        )
        farray_types.ensure_unit_magnitude_varray(
            varray=varray_3d,
            tolerance=self.tolerance,
            param_name="<uvfield_3d>",
        )

    @classmethod
    def from_3d_vfield(
        cls,
        vfield_3d: VectorField_3D,
        *,
        tolerance: validate_tolerances.Tolerance = validate_tolerances.DEFAULT_TOLERANCE,
    ) -> Self:
        return cls(
            fdata=vfield_3d.fdata,
            domain=vfield_3d.domain,
            field_name=vfield_3d.field_name,
            latex_label=vfield_3d.latex_label,
            comp_axes=vfield_3d.comp_axes,
            sim_time=vfield_3d.sim_time,
            tolerance=tolerance,
        )


@dataclass(frozen=True)
class RankTwoTensorField_3D(_field_models.Field):
    """3D rank-2 tensor field: num_ranks=2, num_comps=9, num_sdims=3."""

    fdata: _field_data.Rank2TensorData_3D
    domain: domain_models.UniformGridDomain_3D

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()
        _field_data.ensure_3d_r2tdata(
            r2tdata_3d=self.fdata,
            param_name="<r2tfield_3d.fdata>",
        )

    @classmethod
    def from_3d_r2tarray(
        cls,
        *,
        r2tarray_3d: NDArray[Any],
        uniform_grid_domain_3d: domain_models.UniformGridDomain_3D,
        field_name: str,
        latex_label: str,
        sim_time: float | None = None,
    ) -> "RankTwoTensorField_3D":
        """Construct a 3D rank-2 tensor field directly from a (3, 3, num_x0_cells, num_x1_cells, num_x2_cells) ndarray and a 3D UniformGridDomain."""
        return cls._from_farray(
            farray=r2tarray_3d,
            domain=uniform_grid_domain_3d,
            field_name=field_name,
            latex_label=latex_label,
            sim_time=sim_time,
            fdata_fn=_field_data.Rank2TensorData_3D,
            fdata_param_name="<r2tarray_3d>",
        )


## every concrete 3D field type; extend this when a new rank is added
AnyField_3D = ScalarField_3D | VectorField_3D | RankTwoTensorField_3D


def as_3d_uvfield(
    vfield_3d: VectorField_3D,
    *,
    tolerance: validate_tolerances.Tolerance = validate_tolerances.DEFAULT_TOLERANCE,
) -> UnitVectorField_3D:
    """Zero-copy rewrap of a 3D VectorField_3D into a UnitVectorField_3D with validation."""
    return UnitVectorField_3D.from_3d_vfield(
        vfield_3d=vfield_3d,
        tolerance=tolerance,
    )


##
## === 3D FIELD VALIDATION
##


def ensure_3d_sfield(
    sfield_3d: ScalarField_3D,
    *,
    param_name: str = "<sfield_3d>",
) -> None:
    validate_types.ensure_type(
        param=sfield_3d,
        param_name=param_name,
        valid_types=ScalarField_3D,
    )


def ensure_3d_vfield(
    vfield_3d: VectorField_3D,
    *,
    param_name: str = "<vfield_3d>",
) -> None:
    validate_types.ensure_type(
        param=vfield_3d,
        param_name=param_name,
        valid_types=VectorField_3D,
    )


def ensure_3d_uvfield(
    uvfield_3d: UnitVectorField_3D,
    *,
    param_name: str = "<uvfield_3d>",
) -> None:
    validate_types.ensure_type(
        param=uvfield_3d,
        param_name=param_name,
        valid_types=UnitVectorField_3D,
    )


def ensure_3d_r2tfield(
    r2tfield_3d: RankTwoTensorField_3D,
    *,
    param_name: str = "<r2tfield_3d>",
) -> None:
    validate_types.ensure_type(
        param=r2tfield_3d,
        param_name=param_name,
        valid_types=RankTwoTensorField_3D,
    )


def ensure_same_3d_field_shape(
    *,
    field_3d_a: _field_models.Field,
    field_3d_b: _field_models.Field,
    field_name_a: str = "<field_3d_a>",
    field_name_b: str = "<field_3d_b>",
) -> None:
    """Ensure two 3D Field instances have shape-compatible data arrays."""
    _field_models.ensure_field_metadata(
        field=field_3d_a,
        param_name=field_name_a,
        num_sdims=3,
    )
    _field_models.ensure_field_metadata(
        field=field_3d_b,
        param_name=field_name_b,
        num_sdims=3,
    )
    _field_models.ensure_same_field_shape(
        field_a=field_3d_a,
        field_b=field_3d_b,
        field_name_a=field_name_a,
        field_name_b=field_name_b,
    )


def ensure_same_3d_field_domains(
    *,
    field_3d_a: _field_models.Field,
    field_3d_b: _field_models.Field,
    field_name_a: str = "<field_3d_a>",
    field_name_b: str = "<field_3d_b>",
) -> None:
    """Ensure two 3D Field instances have matching UniformGridDomain objects."""
    _field_models.ensure_field_metadata(
        field=field_3d_a,
        param_name=field_name_a,
        num_sdims=3,
    )
    _field_models.ensure_field_metadata(
        field=field_3d_b,
        param_name=field_name_b,
        num_sdims=3,
    )
    if field_3d_a.domain != field_3d_b.domain:
        raise ValueError(
            f"`{field_name_a}.domain` must match `{field_name_b}.domain`.",
        )


def ensure_same_3d_field_shape_and_domains(
    *,
    field_3d_a: _field_models.Field,
    field_3d_b: _field_models.Field,
    field_name_a: str = "<field_3d_a>",
    field_name_b: str = "<field_3d_b>",
) -> None:
    """Ensure two 3D Field instances have matching data shapes and domains."""
    ensure_same_3d_field_shape(
        field_3d_a=field_3d_a,
        field_3d_b=field_3d_b,
        field_name_a=field_name_a,
        field_name_b=field_name_b,
    )
    ensure_same_3d_field_domains(
        field_3d_a=field_3d_a,
        field_3d_b=field_3d_b,
        field_name_a=field_name_a,
        field_name_b=field_name_b,
    )


##
## === EXTRACT NDARRAY FROM FIELDS
##


def extract_3d_sarray(
    sfield_3d: ScalarField_3D,
    *,
    param_name: str = "<sfield_3d>",
) -> NDArray[Any]:
    """Validate and extract the underlying (num_x0_cells, num_x1_cells, num_x2_cells) ndarray from a 3D scalar field."""
    ensure_3d_sfield(
        sfield_3d=sfield_3d,
        param_name=param_name,
    )
    return _field_data.extract_3d_sarray_from_sdata(
        sdata_3d=sfield_3d.fdata,
        param_name=f"{param_name}.fdata",
    )


def extract_3d_varray(
    vfield_3d: VectorField_3D,
    *,
    param_name: str = "<vfield_3d>",
) -> NDArray[Any]:
    """Validate and extract the underlying (3, num_x0_cells, num_x1_cells, num_x2_cells) ndarray from a 3D vector field."""
    ensure_3d_vfield(
        vfield_3d=vfield_3d,
        param_name=param_name,
    )
    return _field_data.extract_3d_varray_from_vdata(
        vdata_3d=vfield_3d.fdata,
        param_name=f"{param_name}.fdata",
    )


def extract_3d_r2tarray(
    r2tfield_3d: RankTwoTensorField_3D,
    *,
    param_name: str = "<r2tfield_3d>",
) -> NDArray[Any]:
    """Validate and extract the underlying (3, 3, num_x0_cells, num_x1_cells, num_x2_cells) ndarray from a 3D rank-2 tensor field."""
    ensure_3d_r2tfield(
        r2tfield_3d=r2tfield_3d,
        param_name=param_name,
    )
    return _field_data.extract_3d_r2tarray_from_r2tdata(
        r2tdata_3d=r2tfield_3d.fdata,
        param_name=f"{param_name}.fdata",
    )


##
## === RENDERING FIELD LABEL
##


def get_sfield_latex_label(
    sfield_3d: ScalarField_3D,
    *,
    param_name: str = "<sfield_3d>",
) -> latex_labels.LatexLabel:
    """Return the label for a scalar field.

    Example: sfield with label `\\rho` -> content `\\rho`
    """
    ensure_3d_sfield(
        sfield_3d=sfield_3d,
        param_name=param_name,
    )
    return latex_labels.LatexLabel(content=sfield_3d.latex_label)


def get_vcomp_latex_label(
    vfield_3d: VectorField_3D,
    *,
    comp_axis: cartesian_axes.AxisLike_3D,
    param_name: str = "<vfield_3d>",
) -> latex_labels.LatexLabel:
    """Return the label for a vector field component.

    Uses big square brackets with a numeric subscript.
    Example: vfield with label `\\vec{v}` + axis X0 -> content `\\left[\\vec{v}\\right]_0`
    """
    ensure_3d_vfield(
        vfield_3d=vfield_3d,
        param_name=param_name,
    )
    comp_index = cartesian_axes.get_axis_index(comp_axis)
    return latex_labels.LatexLabel(content=rf"\left[{vfield_3d.latex_label}\right]_{comp_index}")


## } MODULE
