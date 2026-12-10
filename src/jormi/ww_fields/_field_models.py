## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import re
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Self,
)

## third-party
from numpy.typing import NDArray

## local
from jormi.ww_fields import _domain_models, _field_data
from jormi.ww_plots import latex_labels
from jormi.ww_validation import validate_arrays, validate_types

##
## === BASE FIELD TYPE
##


@dataclass(frozen=True)
class Field:
    """
    Generic field: `FieldData` + `Domain` + identity + (optional) simulation time.

    Specialised field types in the uniform-grid and point-cloud packages build on
    this and add additional constraints on the underlying `FieldData` and metadata.
    """

    fdata: _field_data.FieldData
    domain: _domain_models.Domain
    field_name: str
    latex_label: str
    sim_time: float | None = None

    def __post_init__(
        self,
    ) -> None:
        ## validate the wrapped data and its domain alignment
        self._ensure_fdata()
        self._ensure_domain_matches_fdata_shape()
        ## validate descriptive field metadata
        self._ensure_snake_case_field_name()
        self._ensure_undelimited_latex_label()
        self._ensure_sim_time()

    def _ensure_fdata(
        self,
    ) -> None:
        _field_data.ensure_fdata(
            fdata=self.fdata,
            param_name="<field.fdata>",
        )

    def _ensure_domain_matches_fdata_shape(
        self,
    ) -> None:
        _domain_models.ensure_domain(
            domain=self.domain,
            param_name="<field.domain>",
        )
        if self.fdata.sdims_shape != self.domain.expected_sdims_shape:
            raise ValueError(
                "`Field` data-array shape does not match the domain's expected shape:"
                f" sdims_shape={self.fdata.sdims_shape},"
                f" expected_sdims_shape={self.domain.expected_sdims_shape}.",
            )

    def _ensure_snake_case_field_name(
        self,
    ) -> None:
        validate_types.ensure_nonempty_string(
            param=self.field_name,
            param_name="<field_name>",
        )
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.field_name):
            raise ValueError(
                "`<field_name>` must be snake_case (lowercase letters, digits, underscores,"
                f" starting with a letter), got: {self.field_name!r}",
            )

    def _ensure_undelimited_latex_label(
        self,
    ) -> None:
        validate_types.ensure_nonempty_string(
            param=self.latex_label,
            param_name="<latex_label>",
        )
        if "$" in self.latex_label:
            raise ValueError(
                "`<latex_label>` should not contain `$`; "
                "provide the raw LaTeX math content without math-mode delimiters.",
            )

    def _ensure_sim_time(
        self,
    ) -> None:
        validate_types.ensure_finite_float(
            param=self.sim_time,
            param_name="<sim_time>",
            allow_none=True,
        )

    @classmethod
    def _from_farray(
        cls,
        *,
        farray: NDArray[Any],
        domain: _domain_models.Domain,
        field_name: str,
        latex_label: str,
        sim_time: float | None = None,
        fdata_fn: Callable[..., _field_data.FieldData],
        fdata_param_name: str = "<farray>",
        **fdata_kwargs: Any,
    ) -> Self:
        fdata = fdata_fn(
            farray=farray,
            param_name=fdata_param_name,
            **fdata_kwargs,
        )
        return cls(
            fdata=fdata,
            domain=domain,
            field_name=field_name,
            latex_label=latex_label,
            sim_time=sim_time,
        )


##
## === GENERIC FIELD VALIDATION
##


def _ensure_field(
    *,
    field: Field,
    param_name: str = "<field>",
) -> None:
    validate_types.ensure_type(
        param=field,
        param_name=param_name,
        valid_types=Field,
    )


def ensure_field_metadata(
    field: Field,
    *,
    num_comps: int | None = None,
    num_sdims: int | None = None,
    num_ranks: int | None = None,
    param_name: str = "<field>",
) -> None:
    """
    Ensure the `field` metadata matches the requested properties.

    Any of `num_comps`, `num_sdims`, or `num_ranks` can be left as `None`
    to skip that check.
    """
    _ensure_field(
        field=field,
        param_name=param_name,
    )
    _field_data.ensure_fdata_metadata(
        fdata=field.fdata,
        num_comps=num_comps,
        num_sdims=num_sdims,
        num_ranks=num_ranks,
        param_name=f"{param_name}.fdata",
    )


def ensure_domain_matches_field(
    *,
    field: Field,
    domain: _domain_models.Domain,
    domain_name: str = "<domain>",
    field_name: str = "<field>",
) -> None:
    """Ensure a `Domain` matches a `Field`."""
    _domain_models.ensure_domain(
        domain=domain,
        param_name=domain_name,
    )
    _ensure_field(
        field=field,
        param_name=field_name,
    )
    if field.domain != domain:
        raise ValueError(
            f"{field_name}.domain does not match {domain_name}.",
        )


def ensure_same_field_shape(
    *,
    field_a: Field,
    field_b: Field,
    field_name_a: str = "<field_a>",
    field_name_b: str = "<field_b>",
) -> None:
    """
    Ensure two Field instances have shape-compatible data arrays.

    This checks that `field_a.fdata.farray` and `field_b.fdata.farray` have
    the same shape.
    """
    _ensure_field(
        field=field_a,
        param_name=field_name_a,
    )
    _ensure_field(
        field=field_b,
        param_name=field_name_b,
    )
    validate_arrays.ensure_same_shape(
        array_a=field_a.fdata.farray,
        array_b=field_b.fdata.farray,
        param_name_a=f"{field_name_a}.fdata.farray",
        param_name_b=f"{field_name_b}.fdata.farray",
    )


##
## === RENDERING FIELD LABEL
##


def get_field_latex_label(
    field: Field,
    *,
    param_name: str = "<field>",
) -> latex_labels.LatexLabel:
    """Return `field.latex_label` wrapped as a `LatexLabel`."""
    _ensure_field(
        field=field,
        param_name=param_name,
    )
    return latex_labels.LatexLabel(content=field.latex_label)


## } MODULE
