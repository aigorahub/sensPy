"""Protocol-specific power analysis functions.

This module provides power analysis for specific discrimination protocols
that require specialized methods beyond the general discrim_power function.

For the general discrimination power function, see senspy.power.discrim_power.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats
from scipy.special import gammaln, xlogy

from senspy.samediff import samediff
from senspy.simulation import samediff_sim
from senspy.twoac import _log_prob_2ac, _lr_test_2ac
from senspy.utils.stats import normal_pvalue


def samediff_power(
    n: int = 1000,
    tau: float = 1.0,
    delta: float = 1.0,
    # Preserve the public keyword names used for same and different sample counts.
    Ns: int = 10,  # noqa: N803
    Nd: int = 10,  # noqa: N803
    alpha: float = 0.05,
    random_state: int | np.random.Generator | None = None,
) -> float:
    """Compute power for same-different test via simulation.

    Computes the power for a same-different discrimination experiment
    with a no-difference null hypothesis via Monte Carlo simulation.

    Parameters
    ----------
    n : int, default=1000
        Number of simulations to run. More simulations give higher precision
        but take longer to compute.
    tau : float, default=1.0
        Decision criterion (tau parameter) under the alternative hypothesis.
    delta : float, default=1.0
        Sensory difference (d-prime) under the alternative hypothesis.
        Must be non-negative.
    Ns : int, default=10
        Number of same-sample pairs per experiment.
    Nd : int, default=10
        Number of different-sample pairs per experiment.
    alpha : float, default=0.05
        Type I error rate (significance level).
    random_state : int, Generator, or None, default=None
        Random number generator seed or instance for reproducibility.

    Returns
    -------
    float
        Estimated power of the test.

    Notes
    -----
    The power is computed via simulation: n datasets are simulated from the
    same-different model with the specified parameters, and for each dataset
    a significance test is performed. The power is the fraction of times
    the p-value is less than alpha.

    Under some parameter combinations, the MLE of delta may not be defined
    and the p-value cannot be computed. Such undefined p-values are ignored
    in the power calculation.

    The estimated power may vary between runs, especially when power is close
    to 0 or 1. Using more simulations (larger n) provides higher precision.

    Examples
    --------
    >>> from senspy import samediff_power
    >>> # Power for detecting delta=2 with tau=1 and sample size 2x10
    >>> samediff_power(n=100, tau=1, delta=2, Ns=10, Nd=10, random_state=42)
    0.82

    References
    ----------
    Christensen, R.H.B., Brockhoff, P.B. (2009). Estimation and inference in
        the same-different test. Food, Quality and Preference, 20, pp. 514-520.
    """
    if n <= 0:
        raise ValueError("'n' must be a positive integer")
    if delta < 0:
        raise ValueError("'delta' must be non-negative")
    if Ns <= 0 or Nd <= 0:
        raise ValueError("'Ns' and 'Nd' must be positive integers")
    if not 0 < alpha < 1:
        raise ValueError("'alpha' must be between 0 and 1")

    # Simulate n datasets
    sim_data = samediff_sim(n, tau, delta, Ns, Nd, random_state=random_state)
    data_array = sim_data.to_array()

    # Compute p-values for each simulated dataset
    p_values = np.full(n, np.nan)

    for i in range(n):
        try:
            result = samediff(
                nsamesame=int(data_array[i, 0]),
                ndiffsame=int(data_array[i, 1]),
                nsamediff=int(data_array[i, 2]),
                ndiffdiff=int(data_array[i, 3]),
            )

            # Check if delta estimate is valid
            delta_hat = result.delta
            if np.isnan(delta_hat):
                continue  # Skip if delta is not estimable

            if delta_hat == 0:
                p_values[i] = 1.0
                continue

            # Compute p-value using profile likelihood
            # Under H0: delta = 0, test H1: delta > 0
            # Use the signed likelihood root statistic
            ll_max = result.log_likelihood

            # Profile likelihood at delta=0
            # When delta=0, optimize over tau only
            def nll_delta_zero(t):
                if t <= 0:
                    return np.inf
                sqrt2 = np.sqrt(2)
                p_ss = 2 * stats.norm.cdf(t / sqrt2) - 1
                p_sd = 2 * stats.norm.cdf(t / sqrt2) - 1  # When delta=0, same formula
                ss, ds = data_array[i, 0], data_array[i, 1]
                sd, dd = data_array[i, 2], data_array[i, 3]
                probs = np.array([p_ss, 1 - p_ss, p_sd, 1 - p_sd])
                probs = np.maximum(probs, 1e-300)
                counts = np.array([ss, ds, sd, dd])
                return -np.sum(counts * np.log(probs))

            try:
                res = optimize.minimize_scalar(
                    nll_delta_zero, bounds=(1e-6, 20), method="bounded"
                )
                ll_null = -res.fun
            except (ValueError, RuntimeError):
                continue

            # Likelihood ratio statistic
            lr_stat = 2 * (ll_max - ll_null)
            if lr_stat < 0:
                lr_stat = 0  # Numerical precision

            # One-sided p-value (testing delta > 0)
            lroot = np.sqrt(lr_stat) if delta_hat > 0 else -np.sqrt(lr_stat)
            p_values[i] = stats.norm.sf(lroot)

        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            # Skip datasets where estimation fails
            continue

    # Power = fraction of p-values < alpha (ignoring NaN)
    valid_pvals = p_values[~np.isnan(p_values)]
    if len(valid_pvals) == 0:
        return float("nan")

    power = np.mean(valid_pvals < alpha)
    return float(power)


@dataclass
class TwoACPowerResult:
    """Result from exact 2-AC power computation.

    Attributes
    ----------
    power : float
        Computed power.
    actual_alpha : float
        Actual size of the test (may differ from nominal alpha due to discreteness).
    samples : int
        Total number of possible outcomes for this sample size.
    discarded : int
        Number of outcomes excluded from the power sum.
    kept : int
        Number of outcomes retained in the power sum.
    p : NDArray[np.float64]
        Probability vector of the multinomial distribution.
    """

    power: float
    actual_alpha: float
    samples: int
    discarded: int
    kept: int
    p: NDArray[np.float64]


def twoac_power(
    tau: float,
    d_prime: float,
    size: int,
    d_prime_0: float = 0.0,
    alpha: float = 0.05,
    tol: float = 1e-5,
    alternative: Literal["two.sided", "less", "greater"] = "two.sided",
) -> TwoACPowerResult:
    """Compute exact power for the 2-AC discrimination protocol.

    Computes the exact power using the signed likelihood root statistic.
    Power is computed by enumerating all possible data outcomes and
    computing the p-value for each.

    Parameters
    ----------
    tau : float
        Threshold parameter under the alternative hypothesis. Must be > 0.
    d_prime : float
        D-prime value under the alternative hypothesis.
    size : int
        Sample size. Must be between 2 and 5000.
    d_prime_0 : float, default=0.0
        D-prime value under the null hypothesis.
    alpha : float, default=0.05
        Significance level. Must be between 0 and 1.
    tol : float, default=1e-5
        Precision for power computation. Lower values give higher precision
        but longer computation times. Use tol=0 for exact computation.
    alternative : str, default="two.sided"
        Type of alternative hypothesis: "two.sided", "less", or "greater".

    Returns
    -------
    TwoACPowerResult
        Result object with power, actual alpha, and diagnostic information.

    Notes
    -----
    The algorithm enumerates all possible data outcomes and computes the
    likelihood ratio p-value for each. Outcomes with very small probability
    (controlled by `tol`) are ignored to improve computation time.

    For large sample sizes, this can be slow since the number of outcomes
    grows as O(n^2). For sample sizes > 200, consider using simulation-based
    methods instead.

    Examples
    --------
    >>> from senspy import twoac_power
    >>> # Exact power computation
    >>> result = twoac_power(tau=0.5, d_prime=0.7, size=50, tol=0)
    >>> print(f"Power: {result.power:.4f}")

    >>> # Power with tolerance for faster computation
    >>> result = twoac_power(tau=0.5, d_prime=0.7, size=50, tol=1e-5)
    >>> print(f"Power: {result.power:.4f}")

    References
    ----------
    Christensen R.H.B., Lee H-S and Brockhoff P.B. (2012). Estimation of
        the Thurstonian model for the 2-AC protocol. Food Quality and
        Preference, 24(1), pp.119-128.
    """
    # Validate inputs
    if tau <= 0:
        raise ValueError("'tau' must be positive")
    if not isinstance(size, Integral) or size < 2 or size > 5000:
        raise ValueError("'size' must be an integer between 2 and 5000")
    if not 0 < alpha < 1:
        raise ValueError("'alpha' must be between 0 and 1")
    if not 0 <= tol < 1:
        raise ValueError("'tol' must be between 0 and 1")
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError("'alternative' must be 'two.sided', 'less', or 'greater'")

    n = int(size)

    outcomes = np.concatenate(
        [
            np.column_stack(
                (np.full(j + 1, n - j), np.arange(j + 1), np.arange(j, -1, -1))
            )
            for j in range(n + 1)
        ]
    )
    pvec = np.exp(_log_prob_2ac(tau, d_prime))
    pvec_null = np.exp(_log_prob_2ac(tau, d_prime_0))
    log_coeff = gammaln(n + 1) - np.sum(gammaln(outcomes + 1), axis=1)

    def mass(probability: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            np.exp(log_coeff + np.sum(xlogy(outcomes, probability), axis=1))
        )

    alternative_mass = mass(pvec)
    null_mass = mass(pvec_null)
    sorted_mass = np.sort(alternative_mass)
    discarded = int(np.sum(np.cumsum(sorted_mass) < tol))
    keep = np.ones(len(outcomes), dtype=bool)
    if discarded > 0:
        cutoff = sorted_mass[discarded - 1]
        keep = (
            alternative_mass >= cutoff
            if sorted_mass[discarded] == cutoff
            else alternative_mass > cutoff
        )
    active = keep | (null_mass > 0)
    evaluated = outcomes[active]
    if d_prime_0 == 0:
        left = evaluated[:, 0]
        right = evaluated[:, 2]
        outside = left + right
        fraction_left = np.divide(
            2 * left, outside, out=np.ones(len(left)), where=outside > 0
        )
        fraction_right = np.divide(
            2 * right, outside, out=np.ones(len(right)), where=outside > 0
        )
        gain = xlogy(left, fraction_left) + xlogy(right, fraction_right)
        lroot = np.sign(right - left) * np.sqrt(2 * np.maximum(0, gain))
        pvals = normal_pvalue(lroot, alternative)
    else:
        pvals = np.array(
            [_lr_test_2ac(y, d_prime_0, alternative)[0] for y in evaluated]
        )
    reject = np.zeros(len(outcomes), dtype=bool)
    reject[active] = pvals <= alpha

    return TwoACPowerResult(
        power=float(np.sum(alternative_mass[keep & reject])),
        actual_alpha=float(np.sum(null_mass[reject])),
        samples=len(outcomes),
        discarded=int(np.count_nonzero(~keep)),
        kept=int(np.count_nonzero(keep)),
        p=np.round(pvec, 4),
    )
