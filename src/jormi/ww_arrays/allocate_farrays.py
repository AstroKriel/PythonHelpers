## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy

from numpy.typing import DTypeLike, NDArray

##
## === BUFFER ALLOCATION
##


def get_or_allocate_farray(
    *,
    farray_shape: tuple[int, ...],
    farray: NDArray[Any] | None = None,
    dtype: DTypeLike | None = None,
) -> NDArray[Any]:
    """
    Return a farray with the requested shape/dtype, reusing the provided farray
    if compatible, otherwise allocate a new farray.
    """
    if dtype is None:
        if farray is not None:
            dtype = farray.dtype
        else:
            dtype = numpy.float64
    else:
        dtype = numpy.dtype(dtype)
    if (farray is None) or (farray.shape != farray_shape) or (farray.dtype != dtype):
        return numpy.empty(farray_shape, dtype=dtype)
    else:
        return farray


## } MODULE
