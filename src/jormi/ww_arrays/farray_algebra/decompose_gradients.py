## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from jormi.ww_arrays.farray_algebra import (
    farray_types,
    tensor_operators,
    vector_operators,
)
from jormi.ww_validation import validate_arrays

##
## === INTERNAL HELPERS
##


def _ensure_same_varray_shapes(
    *,
    varrays_by_name: dict[str, NDArray[Any]],
) -> None:
    for param_name, varray in varrays_by_name.items():
        farray_types.ensure_varray(
            varray=varray,
            param_name=param_name,
        )
    varray_shapes = {_varray.shape for _varray in varrays_by_name.values()}
    if len(varray_shapes) > 1:
        shape_summary = ", ".join(
            f"{_param_name}={_varray.shape}" for _param_name, _varray in varrays_by_name.items()
        )
        raise ValueError(f"vector arrays must share the same shape: {shape_summary}.")


def _ensure_gradient_of_varray(
    *,
    varray: NDArray[Any],
    grad_r2tarray: NDArray[Any],
    varray_name: str,
    grad_name: str,
) -> None:
    farray_types.ensure_r2tarray(
        r2tarray=grad_r2tarray,
        param_name=grad_name,
    )
    if varray.shape[1:] != grad_r2tarray.shape[2:]:
        raise ValueError(
            f"`{varray_name}` and `{grad_name}` must share a location shape:"
            f" got {varray_name}={varray.shape}, {grad_name}={grad_r2tarray.shape}.",
        )


def _compute_inverse_where_positive(
    *,
    sarray: NDArray[Any],
) -> NDArray[Any]:
    inverse_sarray = numpy.zeros_like(sarray)
    numpy.divide(
        1.0,
        sarray,
        out=inverse_sarray,
        where=(sarray > 0),
    )
    return inverse_sarray


def _compute_tangent_uvarray(
    *,
    varray: NDArray[Any],
) -> NDArray[Any]:
    v_magn_sarray = vector_operators.compute_varray_magnitude(varray)
    tangent_uvarray = numpy.zeros_like(varray)
    numpy.divide(
        varray,
        v_magn_sarray,
        out=tangent_uvarray,
        where=(v_magn_sarray > 0),
    )
    return tangent_uvarray


##
## === TNB DECOMPOSITION
##


@dataclass(frozen=True)
class TNBDecomposedFArrays:
    """TNB decomposition of a varray into unit bases and curvature."""

    tangent_uvarray: NDArray[Any]
    normal_uvarray: NDArray[Any]
    binormal_uvarray: NDArray[Any]
    curvature_sarray: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        _ensure_same_varray_shapes(
            varrays_by_name={
                "<tangent_uvarray>": self.tangent_uvarray,
                "<normal_uvarray>": self.normal_uvarray,
                "<binormal_uvarray>": self.binormal_uvarray,
            },
        )
        validate_arrays.ensure_array(
            array=self.curvature_sarray,
            param_name="<curvature_sarray>",
        )
        if self.tangent_uvarray.shape[1:] != self.curvature_sarray.shape:
            raise ValueError(
                "TNBDecomposedFArrays curvature shape must match the location shape of"
                f" vectors: curvature={self.curvature_sarray.shape},"
                f" vectors={self.tangent_uvarray.shape[1:]}.",
            )


def compute_tnb_farrays(
    *,
    varray: NDArray[Any],
    grad_r2tarray: NDArray[Any],
) -> TNBDecomposedFArrays:
    """
    Compute `t_i`, `n_i`, `b_i` and the curvature `sqrt(kappa_i kappa_i)` of a varray `f` from its gradient.

    `grad_r2tarray` holds `grad[j, i] = d_i f_j`. Index notation:
        t_i     = f_i / |f|
        kappa_j = f_i d_i f_j / |f|^2 - f_i f_j f_m d_i f_m / |f|^4
        n_i     = kappa_i / |kappa|
        b_i     = (t x n)_i
    """
    farray_types.ensure_varray(
        varray=varray,
        param_name="<varray>",
    )
    _ensure_gradient_of_varray(
        varray=varray,
        grad_r2tarray=grad_r2tarray,
        varray_name="<varray>",
        grad_name="<grad_r2tarray>",
    )
    ## |f|^2 = f_i f_i
    f_magn_sq_sarray = vector_operators.compute_sum_of_varray_comps_squared(
        varray=varray,
    )
    ## |f| = sqrt(f_i f_i)
    f_magn_sarray = numpy.sqrt(
        f_magn_sq_sarray,
        dtype=f_magn_sq_sarray.dtype,
    )
    ## t_i = f_i / |f|
    tangent_uvarray = numpy.zeros_like(varray)
    numpy.divide(
        varray,
        f_magn_sarray,
        out=tangent_uvarray,
        where=(f_magn_sarray > 0),
    )
    del f_magn_sarray
    ## term1_j = f_i * (d_i f_j)
    normal_term1_varray = tensor_operators.compute_r2tarray_varray_contraction(
        r2tarray=grad_r2tarray,
        varray=varray,
    )
    ## term2_j = f_i f_j f_m (d_i f_m)
    normal_term2_varray = numpy.einsum(
        "i...,j...,m...,mi...->j...",
        varray,
        varray,
        varray,
        grad_r2tarray,
        optimize=True,
    )
    ## curvature vector kappa_j and magnitude |kappa|
    inv_magn_sq_sarray = _compute_inverse_where_positive(sarray=f_magn_sq_sarray)
    del f_magn_sq_sarray
    inv_magn4_sarray = inv_magn_sq_sarray**2
    kappa_varray = normal_term1_varray * inv_magn_sq_sarray - normal_term2_varray * inv_magn4_sarray
    del (
        normal_term1_varray,
        normal_term2_varray,
        inv_magn_sq_sarray,
        inv_magn4_sarray,
    )
    curvature_sarray = vector_operators.compute_varray_magnitude(kappa_varray)
    ## n_i = kappa_i / |kappa|
    normal_uvarray = numpy.zeros_like(kappa_varray)
    numpy.divide(
        kappa_varray,
        curvature_sarray,
        out=normal_uvarray,
        where=(curvature_sarray > 0.0),
    )
    del kappa_varray
    ## b_i = (t x n)_i
    binormal_uvarray = vector_operators.compute_varray_cross_product(
        f_varray=tangent_uvarray,
        g_varray=normal_uvarray,
    )
    return TNBDecomposedFArrays(
        tangent_uvarray=tangent_uvarray,
        normal_uvarray=normal_uvarray,
        binormal_uvarray=binormal_uvarray,
        curvature_sarray=curvature_sarray,
    )


##
## === MAGNETIC CURVATURE
##


@dataclass(frozen=True)
class MagneticCurvatureFArrays:
    """Curvature, stretching, and compression sarrays of a velocity gradient against a TNB basis."""

    curvature_sarray: NDArray[Any]
    stretching_sarray: NDArray[Any]
    compression_sarray: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        validate_arrays.ensure_array(
            array=self.curvature_sarray,
            param_name="<curvature_sarray>",
        )
        validate_arrays.ensure_array(
            array=self.stretching_sarray,
            param_name="<stretching_sarray>",
        )
        validate_arrays.ensure_array(
            array=self.compression_sarray,
            param_name="<compression_sarray>",
        )
        if any([
                self.curvature_sarray.shape != self.stretching_sarray.shape,
                self.curvature_sarray.shape != self.compression_sarray.shape,
        ]):
            raise ValueError(
                "MagneticCurvatureFArrays components must share the same shape:"
                f" curvature={self.curvature_sarray.shape},"
                f" stretching={self.stretching_sarray.shape},"
                f" compression={self.compression_sarray.shape}.",
            )


def compute_magnetic_curvature_farrays(
    *,
    tangent_uvarray: NDArray[Any],
    normal_uvarray: NDArray[Any],
    grad_v_r2tarray: NDArray[Any],
) -> MagneticCurvatureFArrays:
    """
    Compute the curvature, stretching, and compression terms contributing to the magnetic amplitude and curvature coupling.

    `grad_v_r2tarray` holds `grad[j, i] = d_i u_j`. Index notation:
        curvature   = n_i n_j d_i u_j
        stretching  = t_i t_j d_i u_j
        compression = d_i u_i
    """
    _ensure_same_varray_shapes(
        varrays_by_name={
            "<tangent_uvarray>": tangent_uvarray,
            "<normal_uvarray>": normal_uvarray,
        },
    )
    _ensure_gradient_of_varray(
        varray=tangent_uvarray,
        grad_r2tarray=grad_v_r2tarray,
        varray_name="<tangent_uvarray>",
        grad_name="<grad_v_r2tarray>",
    )
    ## curvature = n_i n_j d_i u_j
    curvature_sarray = numpy.einsum(
        "i...,j...,ji...->...",
        normal_uvarray,
        normal_uvarray,
        grad_v_r2tarray,
        optimize=True,
    )
    ## stretching = t_i t_j d_i u_j
    stretching_sarray = numpy.einsum(
        "i...,j...,ji...->...",
        tangent_uvarray,
        tangent_uvarray,
        grad_v_r2tarray,
        optimize=True,
    )
    ## compression = d_i u_i
    compression_sarray = tensor_operators.compute_r2tarray_trace(grad_v_r2tarray)
    return MagneticCurvatureFArrays(
        curvature_sarray=curvature_sarray,
        stretching_sarray=stretching_sarray,
        compression_sarray=compression_sarray,
    )


def compute_stretching_farray(
    *,
    b_varray: NDArray[Any],
    grad_v_r2tarray: NDArray[Any],
) -> NDArray[Any]:
    """
    Compute the dynamo stretching term `t_i t_j d_i u_j` with `t_i = b_i / |b|`.

    Leaner than `compute_magnetic_curvature_farrays`; it needs no normal vector and so no gradient of `b`.
    """
    farray_types.ensure_varray(
        varray=b_varray,
        param_name="<b_varray>",
    )
    _ensure_gradient_of_varray(
        varray=b_varray,
        grad_r2tarray=grad_v_r2tarray,
        varray_name="<b_varray>",
        grad_name="<grad_v_r2tarray>",
    )
    tangent_uvarray = _compute_tangent_uvarray(varray=b_varray)
    stretching_sarray = numpy.einsum(
        "i...,j...,ji...->...",
        tangent_uvarray,
        tangent_uvarray,
        grad_v_r2tarray,
        optimize=True,
    )
    return stretching_sarray


##
## === LORENTZ FORCE
##


@dataclass(frozen=True)
class LorentzForceFArrays:
    """Lorentz force decomposition: total force, magnetic tension, and perpendicular pressure gradient farrays."""

    lorentz_varray: NDArray[Any]
    tension_varray: NDArray[Any]
    grad_p_perp_varray: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        _ensure_same_varray_shapes(
            varrays_by_name={
                "<lorentz_varray>": self.lorentz_varray,
                "<tension_varray>": self.tension_varray,
                "<grad_p_perp_varray>": self.grad_p_perp_varray,
            },
        )


def compute_lorentz_force_farrays(
    *,
    b_varray: NDArray[Any],
    tnb_farrays: TNBDecomposedFArrays,
    grad_b_magn_sq_varray: NDArray[Any],
) -> LorentzForceFArrays:
    """
    Compute the Lorentz force decomposition from the TNB basis of `b` and `d_i (b_k b_k)`. Index notation:

        tension_i     = (b_k b_k) kappa_i
        grad_p_perp_i = d_i (b_k b_k / 2) - t_i t_j d_j (b_k b_k / 2)
        lorentz_i     = tension_i - grad_p_perp_i
    """
    _ensure_same_varray_shapes(
        varrays_by_name={
            "<b_varray>": b_varray,
            "<tnb_farrays.tangent_uvarray>": tnb_farrays.tangent_uvarray,
            "<grad_b_magn_sq_varray>": grad_b_magn_sq_varray,
        },
    )
    tangent_uvarray = tnb_farrays.tangent_uvarray
    normal_uvarray = tnb_farrays.normal_uvarray
    curvature_sarray = tnb_farrays.curvature_sarray
    ## d_i p where p = |b|^2 / 2
    grad_p_varray = 0.5 * grad_b_magn_sq_varray
    ## pressure aligned with b: t_i t_j d_j p
    grad_p_aligned_varray = numpy.einsum(
        "i...,j...,j...->i...",
        tangent_uvarray,
        tangent_uvarray,
        grad_p_varray,
        optimize=True,
    )
    ## tension_i = |b|^2 kappa_i
    b_magn_sq_sarray = vector_operators.compute_sum_of_varray_comps_squared(
        varray=b_varray,
    )
    tension_scalar_sarray = b_magn_sq_sarray * curvature_sarray
    del b_magn_sq_sarray
    tension_varray = tension_scalar_sarray[numpy.newaxis, ...] * normal_uvarray
    del tension_scalar_sarray
    ## grad_p_perp_i = d_i p - t_i t_j d_j p
    grad_p_perp_varray = grad_p_varray - grad_p_aligned_varray
    del grad_p_varray, grad_p_aligned_varray
    ## lorentz_i = tension_i - grad_p_perp_i
    lorentz_varray = tension_varray - grad_p_perp_varray
    return LorentzForceFArrays(
        lorentz_varray=lorentz_varray,
        tension_varray=tension_varray,
        grad_p_perp_varray=grad_p_perp_varray,
    )


## } MODULE
