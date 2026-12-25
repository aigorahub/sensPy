"""A-not-A analysis from hit and false alarm counts."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real

import numpy as np
from scipy import stats


@dataclass
class ANotAResult:
    """Estimates, raw hit and false alarm rates, and the exact p-value."""

    d_prime: float
    se_d_prime: float
    p_value: float
    hit_rate: float
    false_alarm_rate: float
    data: dict[str, int]


def anota(
    x1: int | float | None = None,
    n1: int | float | None = None,
    x2: int | float | None = None,
    n2: int | float | None = None,
    *,
    hits: int | float | None = None,
    n_a: int | float | None = None,
    false_alarms: int | float | None = None,
    n_not_a: int | float | None = None,
    adjustment: str = "macmillan",
) -> ANotAResult:
    """Estimate d-prime from A-not-A hit and false alarm counts.

    Provide x1 (hits), n1 (A trials), x2 (false alarms), and n2 (Not-A
    trials), or use their keyword aliases. Since version 0.3.0, convert
    previous correct-rejection counts with x2 = n2 - old_x2.

    The default Macmillan adjustment replaces rates of zero and one
    with 0.5/n and 1 - 0.5/n. The Hautus adjustment adds 0.5 to successes
    and one to trials. Set adjustment="none" to use the raw rates,
    including infinite probits at the endpoints.
    """
    if adjustment not in {"none", "macmillan", "hautus"}:
        raise ValueError("adjustment must be 'none', 'macmillan', or 'hautus'")

    def count(
        original: int | float | None,
        alias: int | float | None,
        name: str,
        alias_name: str,
    ) -> int:
        if original is not None and alias is not None:
            raise ValueError(f"Specify only one of {name} and {alias_name}")
        raw = original if original is not None else alias
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Real):
            raise ValueError(f"{name} must be an integer")
        if not isfinite(raw) or raw != int(raw) or raw < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        return int(raw)

    hit_count = count(x1, hits, "x1", "hits")
    a_trials = count(n1, n_a, "n1", "n_a")
    false_count = count(x2, false_alarms, "x2", "false_alarms")
    not_a_trials = count(n2, n_not_a, "n2", "n_not_a")
    if a_trials <= 0 or not_a_trials <= 0:
        raise ValueError("n1 and n2 must be positive integers")
    if hit_count > a_trials:
        raise ValueError("x1 cannot exceed n1")
    if false_count > not_a_trials:
        raise ValueError("x2 cannot exceed n2")

    def probit(k: int, n: int) -> tuple[float, float]:
        p = k / n
        if adjustment == "hautus":
            p = (k + 0.5) / (n + 1)
        elif adjustment == "macmillan":
            p = min(max(p, 0.5 / n), 1 - 0.5 / n)
        z = float(stats.norm.ppf(p))
        density = float(stats.norm.pdf(z))
        variance = p * (1 - p) / (n * density**2) if density else np.inf
        return z, variance

    z_hit, v_hit = probit(hit_count, a_trials)
    z_false, v_false = probit(false_count, not_a_trials)
    table = [
        [hit_count, a_trials - hit_count],
        [false_count, not_a_trials - false_count],
    ]
    _, p_value = stats.fisher_exact(table, alternative="greater")
    return ANotAResult(
        d_prime=z_hit - z_false,
        se_d_prime=sqrt(v_hit + v_false),
        p_value=float(p_value),
        hit_rate=hit_count / a_trials,
        false_alarm_rate=false_count / not_a_trials,
        data={"x1": hit_count, "n1": a_trials, "x2": false_count, "n2": not_a_trials},
    )
