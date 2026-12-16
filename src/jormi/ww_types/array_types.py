## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any, TypeAlias

## third-party
import numpy

##
## === TYPE ALIASES
##

Array2D: TypeAlias = numpy.ndarray[tuple[int, int], numpy.dtype[numpy.floating[Any]]]

## } MODULE
