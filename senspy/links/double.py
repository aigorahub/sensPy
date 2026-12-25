"""Psychometric links for two independent presentations of a protocol."""

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike
from scipy import special

from senspy.links.psychometric import (
    ArrayFunction,
    FloatArray,
    Link,
    _array,
    duotrio_link,
    tetrad_link,
    threeafc_link,
    triangle_link,
    twoafc_link,
)

ShapedFunction = Callable[[ArrayLike], FloatArray | float]


@dataclass
class DoubleLinkResult:
    """A double link with scalar or array output matching its input."""

    linkinv: ShapedFunction
    linkfun: ShapedFunction
    mu_eta: ShapedFunction
    p_guess: float
    name: str


def _shape(function: ArrayFunction) -> ShapedFunction:
    def evaluate(values: ArrayLike) -> FloatArray | float:
        result = function(values)
        return float(result[0]) if np.ndim(values) == 0 else result

    return evaluate


def _make_double_link(
    name: str,
    single: Link,
    *,
    cutoff: float = np.inf,
    inverse: ArrayFunction | None = None,
) -> DoubleLinkResult:
    guess = single.p_guess**2

    def linkinv(values: ArrayLike) -> FloatArray:
        return single.linkinv(values) ** 2

    def linkfun(values: ArrayLike) -> FloatArray:
        pc = _array(values)
        return single.linkfun(np.sqrt(np.maximum(0, pc)))

    def mu_eta(values: ArrayLike) -> FloatArray:
        d = _array(values)
        result = 2 * single.linkinv(d) * single.mu_eta(d)
        return np.where(d >= cutoff, 0.0, result)

    return DoubleLinkResult(
        linkinv=_shape(linkinv),
        linkfun=_shape(linkfun if inverse is None else inverse),
        mu_eta=_shape(mu_eta),
        p_guess=guess,
        name=name,
    )


def double_twoafc_link() -> DoubleLinkResult:
    """Double 2-AFC link."""

    def inverse(values: ArrayLike) -> FloatArray:
        pc = np.clip(_array(values), 0.25, 1)
        return np.asarray(-sqrt(2) * special.ndtri(-np.expm1(np.log(pc) / 2)))

    return _make_double_link("double_twoAFC", twoafc_link, inverse=inverse)


def double_duotrio_link() -> DoubleLinkResult:
    """Double duo-trio link."""
    return _make_double_link("double_duotrio", duotrio_link, cutoff=20)


def double_triangle_link() -> DoubleLinkResult:
    """Double triangle link."""
    return _make_double_link("double_triangle", triangle_link, cutoff=20)


def double_threeafc_link() -> DoubleLinkResult:
    """Double 3-AFC link."""
    return _make_double_link("double_threeAFC", threeafc_link)


def double_tetrad_link() -> DoubleLinkResult:
    """Double tetrad link."""
    return _make_double_link("double_tetrad", tetrad_link)


def get_double_link(method: str) -> DoubleLinkResult:
    """Get a double link by name, such as 'double_twoAFC'."""
    name = method.lower().replace("-", "").replace("_", "")
    links = {
        "doubletwoafc": double_twoafc_link,
        "double2afc": double_twoafc_link,
        "doubleduotrio": double_duotrio_link,
        "doubletriangle": double_triangle_link,
        "doublethreeafc": double_threeafc_link,
        "double3afc": double_threeafc_link,
        "doubletetrad": double_tetrad_link,
    }
    if name not in links:
        raise ValueError(f"Unknown double method '{method}'. Valid: {list(links)}")
    return links[name]()
