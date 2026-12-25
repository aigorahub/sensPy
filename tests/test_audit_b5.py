"""Regression checks for exact power and constrained hypothesis tests."""

from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import binom, norm

from senspy import (
    discrim,
    discrim_power,
    discrim_sample_size,
    dod_power,
    dprime_compare,
    dprime_table,
    dprime_test,
    posthoc,
    twoac,
    twoac_power,
)
from senspy.dod import optimal_tau
from senspy.dprime_tests import _p_adjust
from senspy.utils.stats import find_critical


def test_exact_and_stable_sample_size_cover_sawtooth_power():
    options = dict(pd_a=0.064, pd_0=0, p_guess=0.5, alpha=0.05, target_power=0.90)
    assert discrim_sample_size(**options, statistic="exact") == 2105
    assert discrim_sample_size(**options, statistic="stable_exact") == 2144
    sizes = np.arange(1, 6001)
    power = binom.sf(binom.isf(0.05, sizes, 0.5), sizes, 0.532)
    assert sizes[power >= 0.9][0] == 2105
    assert sizes[power < 0.9][-1] + 1 == 2144
    assert discrim_power(0, 1, pd_0=0.4, test="similarity") == 0.0
    assert discrim(100, 100, method="twoafc").p_value == pytest.approx(
        2**-100, rel=1e-12
    )
    assert find_critical(3, alpha=0.125, test="similarity") == 0
    assert find_critical(3, alpha=0.125, test="difference") == 3


def test_holm_is_scalar_and_permutation_equivariant():
    raw = np.array([0.01, 0.04, 0.20])
    expected = np.array([0.03, 0.08, 0.20])
    for order in permutations(range(3)):
        order = list(order)
        adjusted = _p_adjust(raw[order, None])
        assert adjusted.shape == (3,)
        assert_allclose(adjusted, expected[order], rtol=0, atol=1e-15)


def test_constrained_comparisons_and_posthoc_signs():
    sizes = [100] * 3
    protocols = ["twoAFC"] * 3
    assert dprime_compare([10, 10, 10], sizes, protocols).stat_value == 0.0
    result = dprime_compare([55, 68, 80], sizes, protocols)
    groups = posthoc(result, test="common", alternative="less", padj_method="none")
    expected = [0.0005176357, 0.5347910160, 0.9995319523]
    assert_allclose([row["p_value"] for row in groups.posthoc], expected, atol=1e-7)
    pairs = posthoc(result, alternative="greater", padj_method="none").posthoc
    assert all(row["estimate"] > 0 and row["p_value"] < 0.5 for row in pairs)
    assert posthoc(result, test="zero").posthoc[0]["stat_value"] > 0
    assert posthoc(result, test=0.5).posthoc[0]["stat_value"] < 0
    with pytest.raises(ValueError, match="base"):
        posthoc(result, test="base", base=0)
    with pytest.raises(ValueError, match="integer"):
        dprime_table([8.5], [10], ["twoAFC"])
    assert isinstance(dprime_test([55, 68, 80], sizes, protocols).p_value, float)


def test_rare_2ac_outcomes_are_kept_in_null_size():
    rare = twoac_power(np.sqrt(2) * norm.ppf(0.999), 0, 2, alpha=0.1, tol=1e-5)
    assert rare.actual_alpha == pytest.approx(2e-6, rel=1e-12)
    assert rare.power == 0
    assert rare.discarded > 0 and rare.kept + rare.discarded == rare.samples
    ordinary = twoac_power(np.sqrt(2) * norm.ppf(0.75), 0, 2, alpha=0.1)
    assert ordinary.actual_alpha == pytest.approx(0.125)
    assert twoac([0, 10, 0]).p_value == 1.0


def test_wald_dod_power_uses_covariance_without_a_gradient():
    result = dod_power(
        0.8,
        sample_size=np.int64(30),
        nsim=np.int64(20),
        statistic="Wald",
        random_state=12,
    )
    assert result.n_used > 0
    assert np.isfinite(result.power)
    tau = optimal_tau(0, method="se_min", do_warn=False)
    assert_allclose(tau["prob"].mean(axis=0), np.full(3, 1 / 3), atol=1e-5)


def test_samediff_power_is_undefined_when_all_fits_fail(monkeypatch):
    from senspy import protocol_power

    def failing_fit(*args, **kwargs):
        raise ValueError("No estimable delta")

    monkeypatch.setattr(protocol_power, "samediff", failing_fit)
    assert np.isnan(protocol_power.samediff_power(n=3))
