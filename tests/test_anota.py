"""Tests of A-not-A counts, boundary corrections, and sensR parity."""

import numpy as np
import pytest
from scipy.stats import norm

from senspy.anota import ANotAResult, anota


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        (
            (80, 100, 20, 100),
            (1.68324246714583, 0.202057988444565, 3.37696184725688e-18),
        ),
        (
            (70, 100, 60, 100),
            (0.271053409572241, 0.182894523752546, 0.0909662074507204),
        ),
        ((20, 100, 80, 100), (-1.68324246714583, 0.202057988444565, 1.0)),
        ((8, 15, 4, 12), (0.514379033202587, 0.495036268022895, 0.258944676268677)),
        ((20, 30, 20, 30), (0.0, 0.334753023403552, 0.607673713218611)),
    ],
)
def test_anota_matches_sensr_1_5_5(counts, expected):
    """Reference data from sensR::AnotA on the fixed Stage 1 build."""
    result = anota(*counts)
    assert isinstance(result, ANotAResult)
    assert result.d_prime == pytest.approx(expected[0], rel=1e-7, abs=1e-10)
    assert result.se_d_prime == pytest.approx(expected[1], rel=2e-6)
    assert result.p_value == pytest.approx(expected[2], rel=1e-12, abs=1e-30)
    assert result.hit_rate == counts[0] / counts[1]
    assert result.false_alarm_rate == counts[2] / counts[3]
    assert result.data == dict(zip(("x1", "n1", "x2", "n2"), counts, strict=True))


def test_anota_aliases_and_migration():
    positional = anota(80, 100, 20, 100)
    assert anota(hits=80, n_a=100, false_alarms=20, n_not_a=100) == positional
    assert anota(80, 100, false_alarms=100 - 80, n_not_a=100) == positional
    with pytest.raises(ValueError, match="only one"):
        anota(80, 100, 20, 100, false_alarms=20)


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ((101, 100, 10, 100), "x1 cannot exceed n1"),
        ((80, 100, 101, 100), "x2 cannot exceed n2"),
        ((-1, 100, 10, 100), "nonnegative integer"),
        ((0, 0, 10, 100), "positive integers"),
        ((True, 100, 10, 100), "integer"),
        ((0.1, 100, 10, 100), "integer"),
        ((np.nan, 100, 10, 100), "integer"),
    ],
)
def test_anota_bad_counts(counts, message):
    with pytest.raises(ValueError, match=message):
        anota(*counts)


def test_whole_real_counts_and_invalid_adjustment():
    assert anota(80.0, 100.0, 20.0, 100.0) == anota(80, 100, 20, 100)
    with pytest.raises(ValueError, match="adjustment"):
        anota(8, 10, 2, 10, adjustment="invalid")


@pytest.mark.parametrize("adjustment", ["macmillan", "hautus"])
def test_perfect_counts_are_corrected_symmetrically(adjustment):
    positive = anota(100, 100, 0, 100, adjustment=adjustment)
    negative = anota(0, 100, 100, 100, adjustment=adjustment)
    assert positive.hit_rate == 1 and positive.false_alarm_rate == 0
    assert np.isfinite(positive.d_prime) and positive.d_prime > 4
    assert negative.d_prime == pytest.approx(-positive.d_prime)
    assert negative.se_d_prime == pytest.approx(positive.se_d_prime)
    assert np.isfinite(anota(0, 100, 0, 100, adjustment=adjustment).se_d_prime)


def test_anota_no_adjustment_keeps_endpoint_probits():
    assert anota(10, 10, 0, 10, adjustment="none").d_prime == np.inf
    assert anota(0, 10, 10, 10, adjustment="none").d_prime == -np.inf
    assert np.isnan(anota(0, 10, 0, 10, adjustment="none").d_prime)


def test_anota_hautus_updates_interior_rates():
    observed = anota(8, 10, 2, 10, adjustment="hautus")
    assert observed.d_prime == pytest.approx(norm.ppf(8.5 / 11) - norm.ppf(2.5 / 11))
    assert observed.hit_rate == 0.8 and observed.false_alarm_rate == 0.2
