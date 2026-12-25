"""2-AC (2-Alternative Constant) protocol for discrimination and preference testing.

The 2-AC protocol is equivalent to a 2-AFC protocol with a "no-difference" option,
or a paired preference test with a "no-preference" option.

Data format: (count_A, count_no_preference, count_B)
"""

import math
import warnings
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize, special, stats

from senspy.utils import normal_pvalue


@dataclass
class TwoACResult:
    """Result from 2-AC protocol analysis.

    Attributes
    ----------
    coefficients : np.ndarray
        2x2 matrix with estimates and standard errors for (tau, d_prime).
    vcov : np.ndarray | None
        2x2 variance-covariance matrix, or None if not computable.
    log_likelihood : float
        Log-likelihood at the MLE.
    data : np.ndarray
        The input data (count_A, count_no_pref, count_B).
    d_prime_0 : float
        Null hypothesis value of d-prime.
    alternative : str
        Alternative hypothesis type.
    statistic : str
        Test statistic type ('likelihood' or 'wald').
    conf_level : float
        Confidence level for intervals.
    stat_value : float | None
        Test statistic value.
    p_value : float | None
        P-value from significance test.
    confint : np.ndarray | None
        Confidence interval for d-prime.
    """

    coefficients: np.ndarray
    vcov: np.ndarray | None
    log_likelihood: float
    data: np.ndarray
    d_prime_0: float
    alternative: str
    statistic: str
    conf_level: float
    stat_value: float | None = None
    p_value: float | None = None
    confint: np.ndarray | None = None

    @property
    def tau(self) -> float:
        """Threshold parameter estimate."""
        return float(self.coefficients[0, 0])

    @property
    def d_prime(self) -> float:
        """D-prime estimate."""
        return float(self.coefficients[1, 0])

    @property
    def se_tau(self) -> float | None:
        """Standard error of tau."""
        se = self.coefficients[0, 1]
        return None if np.isnan(se) else se

    @property
    def se_d_prime(self) -> float | None:
        """Standard error of d-prime."""
        se = self.coefficients[1, 1]
        return None if np.isnan(se) else se

    def __str__(self) -> str:
        """Format result as string."""
        lines = []
        lines.append(f"Results for the 2-AC protocol with data {self.data}:")
        lines.append("")

        # Coefficients table
        lines.append(f"{'':12} {'Estimate':>12} {'Std. Error':>12}")
        tau_se = f"{self.se_tau:.4f}" if self.se_tau is not None else "NA"
        dp_se = f"{self.se_d_prime:.4f}" if self.se_d_prime is not None else "NA"
        lines.append(f"{'tau':<12} {self.tau:>12.4f} {tau_se:>12}")
        lines.append(f"{'d_prime':<12} {self.d_prime:>12.4f} {dp_se:>12}")

        # Confidence interval
        if self.confint is not None:
            lines.append("")
            stat_name = "likelihood root" if self.statistic == "likelihood" else "Wald"
            lines.append(
                f"Two-sided {self.conf_level * 100:.1f}% confidence interval "
                "for d-prime "
                f"based on the {stat_name} statistic:"
            )
            lines.append(
                f"  Lower: {self.confint[0]:.4f}  Upper: {self.confint[1]:.4f}"
            )

        # Significance test
        if self.stat_value is not None and self.p_value is not None:
            lines.append("")
            lines.append("Significance test:")
            stat_name = "Likelihood root" if self.statistic == "likelihood" else "Wald"
            lines.append(
                f"  {stat_name} statistic = {self.stat_value:.4f}, "
                f"p-value = {self.p_value:.4g}"
            )
            alt_text = {
                "two.sided": "different from",
                "less": "less than",
                "greater": "greater than",
            }[self.alternative]
            lines.append(
                f"  Alternative hypothesis: d-prime is {alt_text} {self.d_prime_0}"
            )

        return "\n".join(lines)


def _nll_2ac(tau: float, d_prime: float, data: np.ndarray) -> float:
    """Negative log-likelihood for 2-AC protocol.

    Parameters
    ----------
    tau : float
        Threshold parameter (must be > 0 for valid model).
    d_prime : float
        D-prime parameter.
    data : array
        Counts (n_A, n_no_pref, n_B).

    Returns
    -------
    float
        Negative log-likelihood.
    """
    if tau < 0:
        return np.inf
    observed = data > 0
    return float(-np.dot(data[observed], _log_prob_2ac(tau, d_prime)[observed]))


def _log_prob_2ac(tau: float, d_prime: float) -> np.ndarray:
    lower = (-tau - d_prime) / np.sqrt(2)
    upper = (tau - d_prime) / np.sqrt(2)
    log_left = special.log_ndtr(lower)
    log_right = special.log_ndtr(-upper)
    if lower >= 0:
        big, small = special.log_ndtr(-lower), log_right
    else:
        big, small = special.log_ndtr(upper), log_left
    log_mid = -np.inf if small == big else big + np.log(-np.expm1(small - big))
    return np.array([log_left, log_mid, log_right])


def _profile_nll_2ac(data: np.ndarray, d_prime: float) -> float:
    if data[1] == 0:
        return _nll_2ac(0, d_prime, data)
    if data[0] == 0 and data[2] == 0:
        return 0.0
    fit = optimize.minimize_scalar(
        lambda tau: _nll_2ac(tau, d_prime, data),
        bounds=(0, max(10, abs(d_prime) + 8)),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return float(fit.fun)


def _binomial_deviance_part(
    count: float, expected: float, residual: float, total: float, log_prob: float
) -> float:
    if count == 0.0:
        return expected
    if abs(residual) < 1e-3 * expected:
        t = residual / expected
        # Expansion of (1 + t) * log1p(t) - t about zero.
        return residual * t * (
            1 / 2 - t * (1 / 6 - t * (1 / 12 - t * (1 / 20 - t / 30)))
        )
    return count * (math.log(count / total) - log_prob) - residual


def _zero_middle_deviance(data: np.ndarray, d_prime: float) -> tuple[float, float]:
    """Return the binomial deviance and signed right-count residual at tau=0."""
    left, right = float(data[0]), float(data[2])
    total = left + right
    z = d_prime / math.sqrt(2)
    log_left = float(special.log_ndtr(-z))
    log_right = float(special.log_ndtr(z))
    if abs(d_prime) < 0.5:
        # Separate the small shift from one half before computing the residual.
        shift = (total / 2) * math.erf(d_prime / 2)
        expected_left, expected_right = total / 2 - shift, total / 2 + shift
        residual = (right - left) / 2 - shift
    else:
        tail = float(special.ndtr(-abs(z)))
        small = total * tail if tail else math.exp(
            math.log(total) + min(log_left, log_right)
        )
        if d_prime > 0:
            expected_left, expected_right = small, total - small
            residual = small - left
        else:
            expected_left, expected_right = total - small, small
            residual = right - small
    deviance = 2 * (
        _binomial_deviance_part(left, expected_left, -residual, total, log_left)
        + _binomial_deviance_part(right, expected_right, residual, total, log_right)
    )
    return max(0.0, deviance), residual


def _estimate_2ac(data: np.ndarray, compute_vcov: bool = True) -> dict:
    """Estimate parameters of the 2-AC model.

    Parameters
    ----------
    data : array
        Counts (n_A, n_no_pref, n_B).
    compute_vcov : bool
        Whether to compute variance-covariance matrix.

    Returns
    -------
    dict
        Dictionary with 'coefficients', 'vcov', 'log_likelihood'.
    """
    x = data.astype(float)

    # Handle special cases
    # Case 1: x1>0, x2=0, x3=0 -> d'=-inf, tau=0
    if x[0] > 0 and x[1] == 0 and x[2] == 0:
        tau, d_prime = 0.0, -np.inf
    # Case 2: x1=0, x2>0, x3=0 -> d'=NA, tau=NA
    elif x[0] == 0 and x[1] > 0 and x[2] == 0:
        tau, d_prime = np.nan, np.nan
    # Case 3: x1=0, x2=0, x3>0 -> d'=+inf, tau=0
    elif x[0] == 0 and x[1] == 0 and x[2] > 0:
        tau, d_prime = 0.0, np.inf
    # Case 4: x1>0, x2>0, x3=0 -> d'=-inf, tau=NA
    elif x[0] > 0 and x[1] > 0 and x[2] == 0:
        tau, d_prime = np.nan, -np.inf
    # Case 5: x1=0, x2>0, x3>0 -> d'=+inf, tau=NA
    elif x[0] == 0 and x[1] > 0 and x[2] > 0:
        tau, d_prime = np.nan, np.inf
    # Case 0 and 6: General case with closed-form solution
    else:
        prob = x / np.sum(x)
        gamma = np.cumsum(prob)[:2]  # Cumulative probabilities for categories 1 and 1+2
        z = stats.norm.ppf(gamma) * np.sqrt(2)
        tau = (z[1] - z[0]) / 2
        d_prime = -z[0] - tau

    # Log-likelihood at MLE (saturated model)
    prob = x / np.sum(x)
    prob = np.maximum(prob, 1e-300)  # Avoid log(0)
    log_lik_max = np.sum(x * np.log(prob))

    # Coefficient table
    coef = np.full((2, 2), np.nan)
    coef[:, 0] = [tau, d_prime]

    result = {
        "coefficients": coef,
        "vcov": None,
        "log_likelihood": log_lik_max,
    }

    # Compute vcov and standard errors
    if compute_vcov and np.isfinite(tau) and np.isfinite(d_prime) and tau > 0:
        try:
            hess = _compute_hessian_2ac(tau, d_prime, data)
            vcov = np.linalg.inv(hess)
            result["vcov"] = vcov
            result["coefficients"][:, 1] = np.sqrt(np.diag(vcov))
        except (np.linalg.LinAlgError, ValueError):
            pass

    return result


def _compute_hessian_2ac(
    tau: float, d_prime: float, data: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """Compute Hessian of negative log-likelihood numerically.

    Uses central differences with bounds checking to ensure tau remains positive
    during finite difference steps.
    """
    # The diagonal stencil reaches two steps from the estimate.
    tau_eps = min(eps, tau / 16)

    def nll(params):
        # Ensure tau stays positive
        t, d = params[0], params[1]
        if t <= 0:
            return np.inf
        return _nll_2ac(t, d, data)

    x = np.array([tau, d_prime])
    n = 2
    hess = np.zeros((n, n))

    # Use different step sizes for tau (index 0) and d_prime (index 1)
    eps_vec = np.array([tau_eps, eps])

    for i in range(n):
        for j in range(i, n):
            x_pp = x.copy()
            x_pm = x.copy()
            x_mp = x.copy()
            x_mm = x.copy()

            x_pp[i] += eps_vec[i]
            x_pp[j] += eps_vec[j]
            x_pm[i] += eps_vec[i]
            x_pm[j] -= eps_vec[j]
            x_mp[i] -= eps_vec[i]
            x_mp[j] += eps_vec[j]
            x_mm[i] -= eps_vec[i]
            x_mm[j] -= eps_vec[j]

            nll_pp = nll(x_pp)
            nll_pm = nll(x_pm)
            nll_mp = nll(x_mp)
            nll_mm = nll(x_mm)

            # Check for invalid values
            if not np.all(np.isfinite([nll_pp, nll_pm, nll_mp, nll_mm])):
                raise ValueError(
                    "Hessian computation encountered invalid likelihood values"
                )

            hess[i, j] = (nll_pp - nll_pm - nll_mp + nll_mm) / (
                4 * eps_vec[i] * eps_vec[j]
            )
            hess[j, i] = hess[i, j]

    return hess


def _lr_test_2ac(
    data: np.ndarray,
    d_prime_0: float = 0.0,
    alternative: str = "two.sided",
) -> tuple[float, float]:
    """Compute likelihood ratio test for 2-AC.

    Returns
    -------
    tuple[float, float]
        (p_value, lroot) where lroot is the signed likelihood root statistic.
    """
    x = data.astype(float)

    if d_prime_0 == 0.0:
        left, right = float(x[0]), float(x[2])
        outer = left + right
        lroot = 0.0
        if outer > 0:
            t = (right - left) / outer
            if abs(t) < 1e-3:
                # Stable series for opposing likelihood terms near a tie.
                t2 = t * t
                lr = outer * t2 * (1 + t2 * (
                    1 / 6 + t2 * (1 / 15 + t2 * (1 / 28 + t2 / 45))
                ))
            else:
                lr = 2 * max(0.0, sum(
                    count * math.log(2 * (count / outer))
                    for count in (left, right) if count > 0
                ))
            lroot = math.copysign(math.sqrt(lr), t)
    elif x[1] == 0:
        lr, residual = _zero_middle_deviance(x, d_prime_0)
        lroot = math.copysign(math.sqrt(lr), residual)
    else:
        est = _estimate_2ac(data, compute_vcov=False)
        d_prime_hat = est["coefficients"][1, 0]
        nll_0 = _profile_nll_2ac(x, d_prime_0)
        lr = 2 * (est["log_likelihood"] + nll_0)
        if np.isnan(lr):
            raise ValueError("2-AC likelihood ratio is undefined")
        lroot = 0.0 if lr <= 0 else float(
            np.sign(d_prime_hat - d_prime_0) * np.sqrt(lr)
        )

    # P-value based on alternative
    if alternative == "greater":
        p_value = stats.norm.sf(lroot)
    elif alternative == "less":
        p_value = stats.norm.cdf(lroot)
    else:  # two.sided
        p_value = 2 * stats.norm.sf(np.abs(lroot))

    return p_value, lroot


def _wald_confint_2ac(
    d_prime: float,
    se_d_prime: float,
    level: float = 0.95,
) -> np.ndarray:
    """Compute Wald confidence interval for d-prime."""
    alpha = (1 - level) / 2
    z = stats.norm.ppf(1 - alpha)
    return np.array([d_prime - z * se_d_prime, d_prime + z * se_d_prime])


def _profile_confint_2ac(
    data: np.ndarray,
    log_lik_max: float,
    d_prime_hat: float,
    se_d_prime: float | None = None,
    level: float = 0.95,
    n_steps: int = 100,
) -> np.ndarray:
    """Compute profile likelihood confidence interval for d-prime.

    Parameters
    ----------
    data : np.ndarray
        Counts (n_A, n_no_pref, n_B).
    log_lik_max : float
        Log-likelihood at the MLE.
    d_prime_hat : float
        MLE of d-prime.
    se_d_prime : float | None
        Pre-calculated standard error of d-prime (to avoid redundant computation).
    level : float
        Confidence level.
    n_steps : int
        Number of steps for profile likelihood grid.

    Returns
    -------
    np.ndarray
        Confidence interval [lower, upper].
    """
    if not np.isfinite(d_prime_hat):
        return np.array([np.nan, np.nan])
    cutoff = float(stats.chi2.ppf(level, 1))
    zero_middle = data[1] == 0

    def objective(d_prime: float) -> float:
        if zero_middle:
            return _zero_middle_deviance(data, d_prime)[0] - cutoff
        return 2 * (log_lik_max + _profile_nll_2ac(data, d_prime)) - cutoff

    xtol = np.finfo(float).tiny if zero_middle else 2e-12
    initial_step = se_d_prime if se_d_prime is not None and se_d_prime > 0 else 1.0
    if zero_middle:
        # The smaller bin gives the scale for bracketing a narrow interval.
        smaller_count = float(min(data[0], data[2]))
        initial_step = max(1.0 / math.sqrt(smaller_count), math.ulp(d_prime_hat))
    if not np.isfinite(initial_step):
        initial_step = 1.0
    limits = []
    for side in (-1, 1):
        step = initial_step
        for _ in range(max(1, min(n_steps, 16))):
            end = d_prime_hat + side * step
            if objective(end) >= 0:
                lo, hi = sorted((d_prime_hat, end))
                limits.append(float(optimize.brentq(objective, lo, hi, xtol=xtol)))
                break
            step *= 2
        else:
            warnings.warn(
                "Could not bracket a 2-AC profile interval endpoint", stacklevel=2
            )
            limits.append(np.nan)
    return np.asarray(limits)


def twoac(
    data: ArrayLike,
    d_prime_0: float = 0.0,
    conf_level: float = 0.95,
    statistic: str = "likelihood",
    alternative: str = "two.sided",
) -> TwoACResult:
    """Analyze data from the 2-AC (2-Alternative Constant) protocol.

    The 2-AC protocol is equivalent to a 2-AFC protocol with a "no-difference"
    option, or a paired preference test with a "no-preference" option.

    Parameters
    ----------
    data : array-like
        A non-negative integer vector of length 3 with counts in the form
        (prefer_A, no_preference, prefer_B). If prefer_B > prefer_A, the
        estimate of d-prime is positive.
    d_prime_0 : float, default 0.0
        Value of d-prime under the null hypothesis.
    conf_level : float, default 0.95
        Confidence level for confidence intervals.
    statistic : str, default "likelihood"
        Test statistic type: "likelihood" or "wald".
    alternative : str, default "two.sided"
        Alternative hypothesis: "two.sided", "less", or "greater".

    Returns
    -------
    TwoACResult
        Result object with estimates, confidence intervals, and test results.
        The likelihood interval is computed even when covariance is unavailable.

    Examples
    --------
    >>> from senspy import twoac
    >>> # Simple discrimination test
    >>> result = twoac([2, 2, 6])
    >>> print(f"d-prime = {result.d_prime:.3f}")

    >>> # Discrimination-difference test
    >>> result = twoac([2, 5, 8], d_prime_0=0, alternative="greater")
    >>> print(f"p-value = {result.p_value:.4f}")
    """
    # Validate inputs
    data = np.asarray(data, dtype=float)
    if data.shape != (3,):
        raise ValueError("'data' must be a vector of length 3")
    if not np.all(np.isfinite(data)) or np.any(np.abs(data - np.round(data)) > 1e-8):
        raise ValueError("'data' must contain finite integer values")
    if np.any(data < 0):
        raise ValueError("'data' must contain non-negative values")
    data = np.round(data)
    with np.errstate(over="ignore"):
        total = np.sum(data)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("'data' must have a finite positive total")
    if not isinstance(d_prime_0, Real) or not math.isfinite(d_prime_0):
        raise ValueError("'d_prime_0' must be a finite scalar")

    statistic = statistic.lower()
    if statistic not in ("likelihood", "wald"):
        raise ValueError("'statistic' must be 'likelihood' or 'wald'")

    alternative = alternative.lower().replace("-", ".").replace("_", ".")
    if (
        alternative != "two.sided"
        and alternative != "less"
        and alternative != "greater"
    ):
        raise ValueError("'alternative' must be 'two.sided', 'less', or 'greater'")

    if not 0 < conf_level < 1:
        raise ValueError("'conf_level' must be between 0 and 1")

    # Get ML estimates
    est = _estimate_2ac(data, compute_vcov=True)
    d_prime = est["coefficients"][1, 0]
    se_d_prime = est["coefficients"][1, 1]

    # Initialize result
    result = TwoACResult(
        coefficients=est["coefficients"],
        vcov=est["vcov"],
        log_likelihood=est["log_likelihood"],
        data=data,
        d_prime_0=d_prime_0,
        alternative=alternative,
        statistic=statistic,
        conf_level=conf_level,
    )

    # Compute test statistic
    if statistic == "likelihood":
        p_value, lroot = _lr_test_2ac(data, d_prime_0, alternative)
        result.stat_value = lroot
        result.p_value = p_value
    elif statistic == "wald" and est["vcov"] is not None:
        wald_stat = (d_prime - d_prime_0) / se_d_prime
        result.stat_value = wald_stat
        p_val = normal_pvalue(wald_stat, alternative)
        result.p_value = float(p_val.item())

    # Compute confidence interval
    if statistic == "likelihood":
        result.confint = _profile_confint_2ac(
            data, est["log_likelihood"], d_prime, se_d_prime, conf_level
        )
    elif est["vcov"] is not None:
        result.confint = _wald_confint_2ac(d_prime, se_d_prime, conf_level)

    return result
