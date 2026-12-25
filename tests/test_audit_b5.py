"""Regression checks for exact power and constrained hypothesis tests."""

from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import binom, chi2, norm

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


def test_exact_cutoff_checks_alpha_without_inflation():
    options = dict(pd_a=1.0, p_guess=0.5, target_power=0.9)
    for statistic in ("exact", "stable_exact"):
        assert discrim_sample_size(**options, alpha=0.125, statistic=statistic) == 3
        assert discrim_sample_size(
            **options, alpha=np.nextafter(0.125, 0), statistic=statistic
        ) == 4
    n = discrim_sample_size(pd_a=0.5, p_guess=0, target_power=0.9)
    assert discrim_power(0.5, n, p_guess=0) >= 0.9
    assert discrim_power(0.5, n - 1, p_guess=0) < 0.9


def test_perfect_posthoc_and_holm_with_missing_tests():
    fit = dprime_compare([10, 10], [10, 10], ["twoAFC"] * 2)
    for comparison in ("pairwise", "common"):
        for row in posthoc(fit, test=comparison).posthoc:
            assert row["stat_value"] == 0 and row["p_value"] == 1
    assert np.isnan(posthoc(fit).posthoc[0]["estimate"])
    assert np.isnan(posthoc(fit, statistic="Wald").posthoc[0]["p_value"])
    assert posthoc(fit, test=np.int64(1)).test == "value"
    with pytest.raises(ValueError, match="Unknown posthoc statistic"):
        posthoc(fit, statistic="typo")
    for invalid in (False, "typo"):
        with pytest.raises(ValueError, match="Unknown posthoc test"):
            posthoc(fit, test=invalid)
    assert_allclose(_p_adjust([0.01, np.nan, 0.04]), [0.02, np.nan, 0.04])


def test_cld_uses_numeric_order_and_distinct_labels_beyond_26_groups():
    from itertools import combinations

    from senspy.dprime_tests import _get_letters

    groups = [f"group{i}" for i in range(1, 31)]
    labels = _get_letters({f"{a} - {b}": True for a, b in combinations(groups, 2)})
    assert list(labels) == groups
    assert len(set(labels.values())) == 30
    assert labels["group26"] == "z"
    assert labels["group27"] == ".a"


def test_negative_likelihood_ratio_warns_and_returns_zero(monkeypatch):
    import senspy.dprime_tests as comparisons

    monkeypatch.setattr(comparisons, "_dprime_estim", lambda *args: (1.0, 0.2, 100.0))
    with pytest.warns(RuntimeWarning, match="fits worse"):
        fit = dprime_test([6, 7], [10, 10], ["twoAFC"] * 2)
    assert fit.stat_value == 0.0


def test_2ac_small_threshold_profile_hits_both_likelihood_limits(monkeypatch):
    from importlib import import_module

    model = import_module("senspy.twoac")
    counts = [100_000, 1, 100_000]
    fit = twoac(counts)
    assert 0 < fit.tau < 1e-5
    assert np.all(np.isfinite(fit.vcov))
    for d in fit.confint:
        ratio = 2 * (model._profile_nll_2ac(np.asarray(counts), d) + fit.log_likelihood)
        assert ratio == pytest.approx(chi2.ppf(.95, 1), abs=1e-7)
    monkeypatch.setattr(model, "_compute_hessian_2ac", lambda *args: np.zeros((2, 2)))
    no_cov = twoac(counts)
    assert no_cov.vcov is None
    assert_allclose(no_cov.confint, fit.confint, atol=1e-8)
    monkeypatch.setattr(model, "_profile_nll_2ac", lambda *args: -fit.log_likelihood)
    with pytest.warns(UserWarning, match="Could not bracket"):
        assert np.all(np.isnan(twoac(counts).confint))


def test_samediff_keeps_standard_errors_for_tiny_interior_tau():
    from senspy import samediff

    fit = samediff(100, 100_000_000, 50, 100_000_000)
    assert 0 < fit.tau < 1e-5
    assert np.all(np.isfinite([fit.se_tau, fit.se_delta]))


def test_dod_narrow_categories_and_pearson_boundary():
    from senspy import dod
    from senspy.dod import DODControl, _pearson_divergence

    fit = dod(
        [600, 250, 1, 149], [450, 280, 1, 269], statistic="Wald",
        control=DODControl(grad_tol=0.002),
    )
    assert 1e-8 < np.min(np.diff(fit.tau)) < .01
    assert fit.se_d_prime == pytest.approx(.08645, abs=1e-5)
    assert np.isfinite(fit.p_value)
    assert _pearson_divergence(np.array([1, 0, 5]), np.array([2, 0, 4])) == .75
    assert _pearson_divergence(np.array([1, 1, 5]), np.array([2, 0, 4])) == np.inf
    with pytest.warns(UserWarning, match="Covariance unavailable"):
        fit = dod([1, 9], [9, 1], statistic="Pearson")
    assert fit.stat_value == 0.0
    assert fit.p_value == 0.5


@pytest.mark.parametrize("alternative", ["greater", "less", "two.sided"])
def test_dod_power_counts_boundary_fits_and_warns_for_failed_fits(
    monkeypatch, alternative
):
    from importlib import import_module
    from types import SimpleNamespace

    dod_module = import_module("senspy.dod")
    fits = iter([
        SimpleNamespace(convergence=0, vcov=None, d_prime=1e-9),
        SimpleNamespace(convergence=1, vcov=np.eye(1), d_prime=5.0),
    ])
    monkeypatch.setattr(dod_module, "dod_fit", lambda *args, **kwargs: next(fits))
    with pytest.warns(UserWarning, match="1 of 2 simulation fits could not be used"):
        result = dod_power(0, nsim=2, method_tau="equi_prob", statistic="Wald",
                           alternative=alternative, random_state=3)
    assert result.n_used == 1
    assert result.power == 0
    assert result.se_power == 0


def test_wald_posthoc_uses_undefined_se_at_constrained_chance() -> None:
    fit = dprime_compare([10, 10], [100, 100], ["twoAFC", "twoAFC"])
    assert all(np.isnan(row.se_dprime) for row in fit.data)
    different = posthoc(fit, test=.5, statistic="Wald", padj_method="none")
    assert all(np.isnan(row["p_value"]) for row in different.posthoc)
    equal = posthoc(fit, test="zero", statistic="Wald", padj_method="none")
    assert all(row["p_value"] == 1 for row in equal.posthoc)


@pytest.mark.parametrize(("counts", "sizes"), [
    ([5, 99], [5, 100]),
    ([100, 100], [100, 100]),
])
def test_wald_pc_rejects_every_zero_variance(counts, sizes) -> None:
    with pytest.raises(ValueError, match="Boundary cases occurred"):
        dprime_compare(counts, sizes, ["twoAFC", "twoAFC"], statistic="Wald.p")


def test_estimation_and_adjustment_validate_missing_and_unknown_inputs() -> None:
    with pytest.raises(ValueError, match="Unknown estim"):
        dprime_compare([6, 7], [10, 10], ["twoAFC", "twoAFC"], estim="unknown")
    assert_allclose(_p_adjust([.01, np.nan, .04], "bonferroni"), [.02, np.nan, .08])


@pytest.mark.parametrize("statistic", ["exact", "stable_exact"])
def test_exact_sample_size_uses_same_null_probability_as_power(statistic) -> None:
    options = dict(pd_a=1, pd_0=.2, p_guess=.5, alpha=.6)
    n = discrim_sample_size(**options, target_power=.9, statistic=statistic)
    assert discrim_power(**options, sample_size=n) >= .9


def test_twoac_rejects_bad_counts_and_nonfinite_null(monkeypatch) -> None:
    from importlib import import_module

    for counts, message in (
        ([100000.25, 1, 100000], "integer"),
        ([0, 0, 0], "positive total"),
        ([[1], [2], [3]], "vector of length 3"),
        ([1, np.nan, 3], "finite integer"),
    ):
        with pytest.raises(ValueError, match=message):
            twoac(counts)
    with pytest.raises(ValueError, match="finite scalar"):
        twoac([4, 1, 5], d_prime_0=np.nan)
    model = import_module("senspy.twoac")
    monkeypatch.setattr(model, "_profile_nll_2ac", lambda *args: np.nan)
    with pytest.raises(ValueError, match="likelihood ratio is undefined"):
        twoac([4, 1, 5], d_prime_0=.5)


def test_twoac_near_ties_match_sensr_at_large_counts() -> None:
    first = twoac([1.1e9, 0, 1.1e9 + 1])
    assert first.stat_value == pytest.approx(0.0000213201, rel=1e-5)
    far = twoac([1e15, 0, 1e15 + 86e6])
    assert far.p_value == pytest.approx(0.054477736672178034, abs=1e-12)
    assert twoac([1.1e9 + 1, 0, 1.1e9]).stat_value == -first.stat_value


@pytest.mark.parametrize(
    ("counts", "null", "deviance", "p_value"),
    [
        ([1e15, 0, 1e15 + 86e6], 1e-10, 3.688302146346984, 0.054795367933699),
        ([4e15, 0, 4e15 + 1e8], 2e-8, 0.011833298704501, 0.913376220635521),
    ],
)
def test_twoac_zero_middle_stable_deviance_for_test_and_ci(
    counts: list[float], null: float, deviance: float, p_value: float
) -> None:
    fit = twoac(counts, d_prime_0=null)
    assert fit.stat_value is not None and fit.stat_value > 0
    assert fit.stat_value**2 == pytest.approx(deviance, abs=1e-12)
    assert fit.p_value == pytest.approx(p_value, abs=1e-12)

    assert fit.confint is not None
    lo, hi = fit.confint
    assert lo < fit.d_prime < hi
    cutoff = chi2.ppf(fit.conf_level, 1)
    for endpoint, sign in ((lo, 1), (hi, -1)):
        at_endpoint = twoac(counts, d_prime_0=endpoint)
        assert at_endpoint.stat_value == pytest.approx(
            sign * np.sqrt(cutoff), abs=1e-10
        )


def test_twoac_balanced_counts_bracket_a_narrow_profile_interval() -> None:
    count = 1e60
    fit = twoac([count, 0, count])
    half_width = np.sqrt(chi2.ppf(fit.conf_level, 1) * np.pi / (2 * count))
    assert_allclose(fit.confint, [-half_width, half_width], rtol=1e-12, atol=0)
