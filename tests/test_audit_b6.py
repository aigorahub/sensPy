"""Regression coverage for inference, transforms, and plot metadata."""

import numpy as np
import pytest
from scipy import stats

from senspy import betabin, discrim, roc
from senspy.betabin import _compute_hessian
from senspy.plotting import (
    plot_power_curve,
    plot_profile_likelihood,
    plot_roc,
    plot_sample_size_curve,
    plot_sdt_distributions,
)
from senspy.utils import pc_to_pd, pd_to_pc, rescale


@pytest.mark.parametrize("statistic", ["exact", "likelihood", "wald", "score"])
def test_discrim_recomputes_selected_interval_and_retains_null(statistic):
    fit = discrim(2, 20, "twoafc", statistic=statistic, pd0=0.2, double=True)
    refit = discrim(2, 20, "twoafc", statistic=statistic, conf_level=0.9, double=True)
    for parameter in ["pc", "pd", "d_prime"]:
        np.testing.assert_equal(
            fit.confint(level=0.9, parameter=parameter),
            refit.confint(parameter=parameter),
        )
    assert fit.pc == 0.1
    assert fit.pd == fit.d_prime == 0
    assert np.isnan(fit.se_d_prime)
    assert "H0: pd = 0.2" in fit.summary()
    assert "H0: d-prime = 1.5" in discrim(2, 20, d_prime0=1.5).summary()


@pytest.mark.parametrize("x", [0, 20])
def test_discrim_exact_profile_boundary(x):
    fit = discrim(x, 20, statistic="likelihood")
    endpoint = -np.expm1(-stats.chi2.ppf(0.95, 1) / 40)
    expected = [0, endpoint] if x == 0 else [1 - endpoint, 1]
    np.testing.assert_allclose(fit.confint(parameter="pc"), expected, atol=1e-14)
    assert np.isnan(fit.se_pc)
    assert np.isnan(fit.se_pd)
    assert np.isnan(fit.se_d_prime)


@pytest.mark.parametrize("correct", [[0, 0, 0], [1, 2, 3], [10, 10, 10], [6, 6, 6]])
def test_betabin_boundary_maximizers(correct):
    with pytest.warns(UserWarning, match="boundary"):
        fit = betabin(np.column_stack([correct, [10, 10, 10]]), method="triangle")
    assert fit.gamma == 0
    assert fit.mu == pytest.approx(max(0, (np.mean(correct) / 10 - 1 / 3) / (2 / 3)))
    assert fit.lr_overdispersion()[0] == 0
    assert fit.summary().ci_lower["mu"] is None


def test_betabin_interior_and_undefined_intervals():
    fit = betabin([[1, 10], [7, 10], [9, 10]], method="triangle")
    # Live sensR 1.5-5 oracle.
    assert fit.lr_overdispersion()[0] == pytest.approx(5.6115280, abs=1e-6)
    fit.vcov = np.full((2, 2), np.nan)
    summary = fit.summary()
    for parameter in ("mu", "gamma", "pc", "pd", "d_prime"):
        assert np.isnan(summary.ci_lower[parameter])
        assert np.isnan(summary.ci_upper[parameter])


@pytest.mark.parametrize("bad", [[0, 0], [0, 2.5], [0.5, 3], [np.nan, 5]])
def test_betabin_rejects_invalid_counts(bad):
    with pytest.raises(ValueError):
        betabin([bad, [2, 4], [3, 4]])


def test_betabin_hessian_respects_domain():
    x = np.array([2e-6, 1 - 2e-6])

    def objective(params):
        assert np.all((1e-6 < params) & (params < 1 - 1e-6))
        return float(np.sum((params - x) ** 2))

    np.testing.assert_allclose(_compute_hessian(objective, x), 2 * np.eye(2), atol=1e-8)


def test_roc_has_exact_endpoints_and_labels_se_bands():
    result = roc(d=10, se_d=0.1, se_type="SE")
    for coordinates in (result.fpr, result.tpr, result.lower, result.upper):
        assert coordinates is not None
        np.testing.assert_array_equal(coordinates[[0, -1]], [0, 1])
    fig = plot_roc(result)
    assert fig.data[0].name == "±1 SE"
    assert "±1 SE" in fig.layout.annotations[0].text
    assert plot_roc(roc(d=1, se_d=0.1, ci_alpha=0.1)).data[0].name == "90% CI"


@pytest.mark.parametrize("bad", [-0.01, 1.01, np.nan, np.inf])
def test_transforms_validate_probability_domains(bad):
    for transform in (pc_to_pd, pd_to_pc):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            transform(bad, 0.5)
    for name in ("pc", "pd"):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            rescale(**{name: bad})
    with np.errstate(divide="raise", invalid="raise"):
        assert np.isnan(rescale(pd=0, se=0.1).se_d_prime)


def test_plot_ranges_and_reference_lines():
    fig = plot_sdt_distributions(d_prime=-9)
    assert fig.data[0].x[0] == -13
    assert fig.data[0].x[-1] == 4

    profile = plot_profile_likelihood([0, 1, 2], [-8, -4, -6], relative=False)
    assert profile.layout.shapes[0].y0 == pytest.approx(
        -4 - stats.chi2.ppf(0.95, 1) / 2
    )
    power = plot_power_curve([0, 1, 2], [0.1, 0.6, 0.9], alpha=0.1)
    assert power.layout.shapes[1].y0 == 0.1
    sample = plot_sample_size_curve([0.9, 0.6, 0.8], [50, 20, 40], target_power=0.7)
    assert sample.layout.annotations[0].y == pytest.approx(30)
