"""Transformation utilities for sensPy.

This module provides functions for converting between different scales
used in sensory discrimination:
- pc: proportion correct
- pd: proportion of discriminators
- d_prime: sensitivity (d')

These functions correspond to utilities in sensR's utils.R file.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from senspy.core.base import RescaleResult
from senspy.core.types import Protocol, parse_protocol


def _probability_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if np.any(~np.isfinite(array) | (array < 0) | (array > 1)):
        raise ValueError(f"{name} must be in [0, 1]")
    return array


def pc_to_pd(
    pc: ArrayLike,
    p_guess: float,
) -> NDArray[np.floating]:
    """Convert proportion correct to proportion of discriminators.

    Parameters
    ----------
    pc : array_like
        Proportion correct. Values must be in [0, 1].
    p_guess : float
        Guessing probability (chance level).

    Returns
    -------
    ndarray
        Proportion of discriminators. Values in [0, 1].

    Notes
    -----
    The relationship is: pd = (pc - p_guess) / (1 - p_guess)

    Values of pc below p_guess are mapped to pd = 0.

    Corresponds to `pc2pd()` in sensR's utils.R.

    Examples
    --------
    >>> pc_to_pd(0.8, p_guess=0.5)
    array([0.6])
    >>> pc_to_pd(0.6, p_guess=1/3)
    array([0.4])
    """
    probability = _probability_array(pc, "pc")
    if not 0 <= p_guess < 1:
        raise ValueError(f"p_guess must be in [0, 1), got {p_guess}")
    return np.maximum((probability - p_guess) / (1 - p_guess), 0.0)


def pd_to_pc(
    pd: ArrayLike,
    p_guess: float,
) -> NDArray[np.floating]:
    """Convert proportion of discriminators to proportion correct.

    Parameters
    ----------
    pd : array_like
        Proportion of discriminators. Values should be in [0, 1].
    p_guess : float
        Guessing probability (chance level).

    Returns
    -------
    ndarray
        Proportion correct. Values in [p_guess, 1].

    Notes
    -----
    The relationship is: pc = p_guess + pd * (1 - p_guess)

    Corresponds to `pd2pc()` in sensR's utils.R.

    Examples
    --------
    >>> pd_to_pc(0.6, p_guess=0.5)
    array([0.8])
    >>> pd_to_pc(0.4, p_guess=1/3)
    array([0.6])
    """
    probability = _probability_array(pd, "pd")
    if not 0 <= p_guess <= 1:
        raise ValueError(f"p_guess must be in [0, 1], got {p_guess}")
    return p_guess + probability * (1 - p_guess)


def rescale(
    pc: ArrayLike | None = None,
    pd: ArrayLike | None = None,
    d_prime: ArrayLike | None = None,
    se: ArrayLike | None = None,
    method: str | Protocol = "triangle",
    *,
    double: bool = False,
) -> RescaleResult:
    """Convert between pc, pd, and d-prime scales.

    Provide exactly one of `pc`, `pd`, or `d_prime`, and optionally
    a standard error. The function will compute the other two scales.

    Parameters
    ----------
    pc : array_like, optional
        Proportion correct.
    pd : array_like, optional
        Proportion of discriminators.
    d_prime : array_like, optional
        Sensitivity (d').
    se : array_like, optional
        Standard error of the provided parameter. If given, standard
        errors for the other parameters will be computed via the
        delta method.
    method : str or Protocol, default "triangle"
        Discrimination protocol. Determines the psychometric function
        used for conversion.

    double : bool, default False
        Use the link for two independent presentations of the method.

    Returns
    -------
    RescaleResult
        Result object with pc, pd, d_prime, and optionally standard errors.

    Notes
    -----
    Corresponds to `rescale()` in sensR's utils.R.

    The conversion uses the psychometric function for the given protocol:
    - pc = psyfun(d_prime, method)
    - d_prime = psyinv(pc, method)
    - pd = (pc - p_guess) / (1 - p_guess)

    Standard errors are propagated using the delta method. An inverse-link
    standard error is undefined at a d-prime estimate of zero.

    Examples
    --------
    >>> result = rescale(d_prime=1.5, method="triangle")
    >>> result.pc
    0.628...
    >>> result.pd
    0.442...

    >>> result = rescale(pc=0.8, method="twoafc")
    >>> result.d_prime
    1.683...

    >>> result = rescale(d_prime=1.5, se=0.2, method="triangle")
    >>> result.se_pc
    0.058...
    """
    # Import here to avoid circular imports
    from senspy.links import get_link, psy_deriv, psy_fun, psy_inv

    # Validate inputs: exactly one of pc, pd, d_prime must be provided
    provided = sum(x is not None for x in [pc, pd, d_prime])
    if provided != 1:
        raise ValueError(
            "Exactly one of pc, pd, or d_prime must be provided. "
            f"Got {provided} arguments."
        )

    protocol = parse_protocol(method)
    p_guess = get_link(protocol, double=double).p_guess

    source = pc if pc is not None else pd if pd is not None else d_prime
    scalar = np.ndim(source) == 0

    def represent(values: NDArray[np.floating]) -> float | NDArray[np.floating]:
        return float(values.item()) if scalar else values

    if pc is not None:
        pc_in = _probability_array(pc, "pc")
        pc_out = np.maximum(pc_in, p_guess)
        pd_out = pc_to_pd(pc_out, p_guess)
        d_prime_out = psy_inv(pc_out, method=protocol, double=double)
    elif pd is not None:
        pd_out = _probability_array(pd, "pd")
        pc_out = pd_to_pc(pd_out, p_guess)
        d_prime_out = psy_inv(pc_out, method=protocol, double=double)
    else:
        assert d_prime is not None
        d_prime_out = np.maximum(
            np.atleast_1d(np.asarray(d_prime, dtype=np.float64)), 0.0
        )
        pc_out = psy_fun(d_prime_out, method=protocol, double=double)
        pd_out = pc_to_pd(pc_out, p_guess)

    result = RescaleResult(
        pc=represent(pc_out),
        pd=represent(pd_out),
        d_prime=represent(d_prime_out),
        method=protocol,
        double=double,
    )
    if se is None:
        return result

    standard_error = np.broadcast_to(np.asarray(se, dtype=np.float64), pc_out.shape)
    derivative = psy_deriv(d_prime_out, method=protocol, double=double)
    if d_prime is not None:
        se_d_prime = standard_error
        se_pc = se_d_prime * derivative
        se_pd = se_pc / (1 - p_guess)
    else:
        if pc is not None:
            se_pc = np.where(pc_in < p_guess, np.nan, standard_error)
            se_pd = se_pc / (1 - p_guess)
        else:
            se_pd = standard_error
            se_pc = se_pd * (1 - p_guess)
        se_d_prime = np.divide(
            se_pc,
            derivative,
            out=np.full_like(se_pc, np.nan),
            where=(d_prime_out > 0) & (derivative > 0),
        )

    result.se_pc = represent(se_pc)
    result.se_pd = represent(se_pd)
    result.se_d_prime = represent(se_d_prime)
    return result
