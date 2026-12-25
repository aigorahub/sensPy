"""Thurstonian links between d-prime and the probability of a correct response."""

from collections.abc import Callable
from dataclasses import dataclass
from math import exp, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize, special

from senspy.core.types import Protocol, parse_protocol

FloatArray = NDArray[np.float64]
ArrayFunction = Callable[[ArrayLike], FloatArray]
ScalarFunction = Callable[[float], float]


@dataclass
class Link:
    """Probability, inverse, and derivative for one discrimination protocol."""

    name: str
    p_guess: float
    linkinv: ArrayFunction
    linkfun: ArrayFunction
    mu_eta: ArrayFunction


def _array(values: ArrayLike) -> FloatArray:
    return np.asarray(np.atleast_1d(values), dtype=np.float64)


def _normal_pdf(x: float) -> float:
    return exp(-x * x / 2) / sqrt(2 * pi)


def _quad(function: ScalarFunction, lower: float = -np.inf) -> float:
    return float(integrate.quad(function, lower, np.inf, epsabs=1e-12, epsrel=1e-10)[0])


def _inverse(
    values: ArrayLike, guess: float, probability: ScalarFunction
) -> FloatArray:
    pc = _array(values)
    result: FloatArray = pc.copy()
    result[pc <= guess] = 0
    result[pc >= 1] = np.inf
    for index in zip(*np.where((pc > guess) & (pc < 1)), strict=True):
        target = float(pc[index])
        result[index] = optimize.brentq(
            lambda d: (guess if d == 0 else probability(d)) - target, 0, 40, xtol=1e-11
        )
    return result


def _numerical_link(
    name: str,
    guess: float,
    probability: ScalarFunction,
    slope: ScalarFunction,
    right_slope: float = 0.0,
) -> Link:
    def linkinv(values: ArrayLike) -> FloatArray:
        d = _array(values)
        result: FloatArray = d.copy()
        positive = np.isfinite(d) & (d > 0)
        result[d <= 0] = guess
        result[d == np.inf] = 1.0
        result[positive] = [
            min(1.0, max(guess, probability(float(x)))) for x in d[positive]
        ]
        return result

    def mu_eta(values: ArrayLike) -> FloatArray:
        d = _array(values)
        result: FloatArray = d.copy()
        positive = np.isfinite(d) & (d > 0)
        result[(d < 0) | (d == np.inf)] = 0.0
        result[d == 0] = right_slope
        result[positive] = [max(0.0, slope(float(x))) for x in d[positive]]
        return result

    return Link(
        name, guess, linkinv, lambda pc: _inverse(pc, guess, probability), mu_eta
    )


def _twoafc_linkinv(d_prime: ArrayLike) -> FloatArray:
    return np.asarray(special.ndtr(np.maximum(0, _array(d_prime)) / sqrt(2)))


def _twoafc_linkfun(pc: ArrayLike) -> FloatArray:
    return np.asarray(sqrt(2) * special.ndtri(np.clip(_array(pc), 0.5, 1)))


def _twoafc_mu_eta(d_prime: ArrayLike) -> FloatArray:
    d = _array(d_prime)
    result: FloatArray = np.where(d < 0, 0.0, np.exp(-(d**2) / 4) / (2 * sqrt(pi)))
    return result


twoafc_link = Link("twoafc", 0.5, _twoafc_linkinv, _twoafc_linkfun, _twoafc_mu_eta)


def _duotrio_probability(d: float) -> float:
    a = special.ndtr(-d / sqrt(2))
    b = special.ndtr(-d / sqrt(6))
    return float(1 - (a + b - 2 * a * b))


def _duotrio_slope(d: float) -> float:
    a = d / sqrt(2)
    b = d / sqrt(6)
    return float(
        _normal_pdf(a) * special.erf(b / sqrt(2)) / sqrt(2)
        + _normal_pdf(b) * special.erf(a / sqrt(2)) / sqrt(6)
    )


duotrio_link = _numerical_link("duotrio", 0.5, _duotrio_probability, _duotrio_slope)


def _triangle_slope(d: float) -> float:
    return float(sqrt(2 / 3) * _normal_pdf(d / sqrt(6)) * special.erf(d / 2))


def _triangle_probability(d: float) -> float:
    return 1.0 if d >= 24 else 1 - _quad(_triangle_slope, lower=d)


triangle_link = _numerical_link(
    "triangle", 1 / 3, _triangle_probability, _triangle_slope
)


def _threeafc_probability(d: float) -> float:
    if d >= 24:
        return 1.0

    def failure(z: float) -> float:
        q = special.ndtr(-z - d / 2)
        return float(_normal_pdf(z - d / 2) * q * (2 - q))

    return 1 - _quad(failure)


def _threeafc_slope(d: float) -> float:
    return float(exp(-d * d / 4) * special.ndtr(d / sqrt(6)) / sqrt(pi))


threeafc_link = _numerical_link(
    "threeafc", 1 / 3, _threeafc_probability, _threeafc_slope, 1 / (2 * sqrt(pi))
)


def _tetrad_probability(d: float) -> float:
    if d >= 24:
        return 1.0

    def failure(z: float) -> float:
        lower = special.ndtr(z - d / 2)
        return float(
            _normal_pdf(z + d / 2) * lower * (2 * special.ndtr(z + d / 2) - lower)
        )

    return 1 - 2 * _quad(failure)


def _tetrad_slope(d: float) -> float:
    return float(2 * exp(-d * d / 4) * special.erf(d / sqrt(12)) / sqrt(pi))


tetrad_link = _numerical_link("tetrad", 1 / 3, _tetrad_probability, _tetrad_slope)


def _hexad_probability(d: float) -> float:
    if d >= 24:
        return 1.0

    def omitted(z: float) -> float:
        x = z - d / 2
        q = special.ndtr(-x - d)
        return float(_normal_pdf(x) * special.ndtr(-x) ** 2 * q * (3 - q * (3 - q)))

    def reversed_order(z: float) -> float:
        x = z + d / 2
        return float(_normal_pdf(x) * special.ndtr(-x) ** 2 * special.ndtr(x - d) ** 3)

    return 1 - 3 * (_quad(omitted) - _quad(reversed_order))


def _hexad_slope(d: float) -> float:
    if d >= 24:
        return 0.0

    def derivative(z: float) -> float:
        upper = z + d / 2
        lower = z - d / 2
        a = special.ndtr(upper) * special.ndtr(-lower)
        b = special.ndtr(lower) * special.ndtr(-upper)
        return float(9 * _normal_pdf(upper) * _normal_pdf(lower) * (a - b) * (a + b))

    return _quad(derivative)


hexad_link = _numerical_link("hexad", 0.1, _hexad_probability, _hexad_slope)


# The normal rule integrates the middle observation. The Legendre rule
# integrates the gap to the other pair inside the two eligible cuts.
_normal_nodes, _normal_weights = special.roots_hermitenorm(64)
_legendre_nodes, _legendre_weights = special.roots_legendre(48)
_middle = _normal_nodes[:, None]
_gap = (_legendre_nodes[None, :] + 1) / 2
_weights = np.outer(_normal_weights / sqrt(2 * pi), _legendre_weights / 2)


def _twofive_probability(d: float, forgiving: bool) -> float:
    if d == 0:
        return 0.4 if forgiving else 0.1
    if abs(d) >= 32:
        return 1.0

    max_gap = max(24.0, abs(d) + 14.0)
    lower = _middle - max_gap * _gap
    upper = _middle + max_gap * _gap
    density = np.exp(-(upper**2) / 2) / sqrt(2 * pi)
    survival = special.ndtr(-upper)
    cdf = special.ndtr(lower)

    def omitted(shift: float) -> float:
        density_minus = np.exp(-((upper - shift) ** 2) / 2) / sqrt(2 * pi)
        density_plus = np.exp(-((upper + shift) ** 2) / 2) / sqrt(2 * pi)
        survival_minus = special.ndtr(shift - upper)
        survival_plus = special.ndtr(-shift - upper)
        cdf_minus = special.ndtr(lower - shift)
        cdf_plus = special.ndtr(lower + shift)

        # Failure means a mixed pair, or a majority pair without forgiveness.
        # The terms condition on which population supplies the middle value.
        mixed = (
            density_plus * survival_plus * cdf_plus
            + (density_minus * survival + density * survival_minus) * cdf_minus
        ) * cdf
        failure = 12 * mixed
        if not forgiving:
            majority = (
                density_minus * survival_minus * cdf**2
                + (density * survival_plus + density_plus * survival) * cdf_plus**2
            )
            failure += 6 * majority
        return float(np.sum(_weights * failure) * max_gap)

    return 1 - omitted(d) - omitted(-d)


def _twofive_link(forgiving: bool) -> Link:
    def probability(d: float) -> float:
        return _twofive_probability(d, forgiving)

    def slope(d: float) -> float:
        # The unclamped probability is even, including near the origin.
        h = 1e-4
        return (
            probability(d - 2 * h)
            - 8 * probability(d - h)
            + 8 * probability(d + h)
            - probability(d + 2 * h)
        ) / (12 * h)

    name, guess = ("twofivef", 0.4) if forgiving else ("twofive", 0.1)
    return _numerical_link(name, guess, probability, slope)


twofive_link = _twofive_link(False)
twofivef_link = _twofive_link(True)

_LINKS = {
    Protocol.DUOTRIO: duotrio_link,
    Protocol.TRIANGLE: triangle_link,
    Protocol.TWOAFC: twoafc_link,
    Protocol.THREEAFC: threeafc_link,
    Protocol.TETRAD: tetrad_link,
    Protocol.HEXAD: hexad_link,
    Protocol.TWOFIVE: twofive_link,
    Protocol.TWOFIVEF: twofivef_link,
}


def get_link(method: str | Protocol, *, double: bool = False) -> Link:
    """Get the single or double psychometric link for a protocol."""
    protocol = parse_protocol(method)
    if double:
        from senspy.links.double import get_double_link

        link = get_double_link(f"double_{protocol.value}")
        return Link(
            link.name,
            link.p_guess,
            lambda x: _array(link.linkinv(x)),
            lambda x: _array(link.linkfun(x)),
            lambda x: _array(link.mu_eta(x)),
        )
    return _LINKS[protocol]


def psy_fun(
    d_prime: ArrayLike, method: str | Protocol = "triangle", *, double: bool = False
) -> FloatArray:
    """Convert nonnegative d-prime to proportion correct."""
    d = _array(d_prime)
    if np.any(d < 0):
        raise ValueError("d_prime must be non-negative")
    return get_link(method, double=double).linkinv(d)


def psy_inv(
    pc: ArrayLike, method: str | Protocol = "triangle", *, double: bool = False
) -> FloatArray:
    """Convert proportion correct to d-prime, with zero at or below chance."""
    pc = _array(pc)
    if np.any((pc < 0) | (pc > 1)):
        raise ValueError("pc must be in [0, 1]")
    return get_link(method, double=double).linkfun(pc)


def psy_deriv(
    d_prime: ArrayLike, method: str | Protocol = "triangle", *, double: bool = False
) -> FloatArray:
    """Compute the probability derivative, using the right derivative at zero."""
    d = _array(d_prime)
    if np.any(d < 0):
        raise ValueError("d_prime must be non-negative")
    return get_link(method, double=double).mu_eta(d)
