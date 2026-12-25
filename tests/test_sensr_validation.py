"""Validation tests comparing sensPy against sensR golden data.

These tests verify numerical parity between the Python implementation
and the reference R package (sensR).
"""

import re

import numpy as np
import pytest

from senspy import discrim, psy_deriv, psy_fun, psy_inv, rescale


class TestPsyFunValidation:
    """Validate psy_fun against sensR psyfun()."""

    @pytest.mark.parametrize(
        "method",
        [
            "duotrio",
            "triangle",
            "twoafc",
            "threeafc",
            "tetrad",
            "hexad",
            "twofive",
            "twofivef",
        ],
    )
    def test_psy_fun_matches_sensr(self, golden_links_data, tolerance, method):
        """Test that psy_fun matches sensR psyfun for exact protocols."""
        if golden_links_data is None:
            pytest.skip("Golden data not available")

        data = golden_links_data["psy_fun"].get(method)
        if data is None:
            pytest.skip(f"No golden data for {method}")

        d_prime = np.array(data["d_prime"])
        expected = np.array(data["expected_pc"])

        result = psy_fun(d_prime, method=method)

        np.testing.assert_allclose(
            result,
            expected,
            rtol=0,
            atol=1e-6,
            err_msg=f"psy_fun mismatch for {method}",
        )


class TestPsyInvValidation:
    """Validate psy_inv against sensR psyinv()."""

    @pytest.mark.parametrize(
        "method",
        [
            "duotrio",
            "triangle",
            "twoafc",
            "threeafc",
            "tetrad",
            "hexad",
            "twofive",
            "twofivef",
        ],
    )
    def test_psy_inv_matches_sensr(self, golden_links_data, tolerance, method):
        """Test that psy_inv matches sensR psyinv for exact protocols."""
        if golden_links_data is None:
            pytest.skip("Golden data not available")

        data = golden_links_data["psy_inv"].get(method)
        if data is None:
            pytest.skip(f"No golden data for {method}")

        pc = np.array(data["pc"])
        expected = np.array(data["expected_d_prime"])

        result = psy_inv(pc, method=method)

        np.testing.assert_allclose(
            result,
            expected,
            rtol=0,
            atol=1e-5,
            err_msg=f"psy_inv mismatch for {method}",
        )


class TestPsyDerivValidation:
    """Validate psy_deriv against sensR psyderiv()."""

    @pytest.mark.parametrize(
        "method",
        [
            "duotrio",
            "triangle",
            "twoafc",
            "threeafc",
            "tetrad",
            "hexad",
            "twofive",
            "twofivef",
        ],
    )
    def test_psy_deriv_matches_sensr(self, golden_links_data, tolerance, method):
        """Test that psy_deriv matches sensR psyderiv for exact protocols."""
        if golden_links_data is None:
            pytest.skip("Golden data not available")

        data = golden_links_data["psy_deriv"].get(method)
        if data is None:
            pytest.skip(f"No golden data for {method}")

        d_prime = np.array(data["d_prime"])
        expected = np.array(data["expected_deriv"])

        result = psy_deriv(d_prime, method=method)

        np.testing.assert_allclose(
            result,
            expected,
            rtol=0,
            atol=1e-6,
            err_msg=f"psy_deriv mismatch for {method}",
        )


class TestDiscrimValidation:
    """Validate discrim against sensR discrim()."""

    def test_discrim_estimates_match_sensr(self, golden_discrim_data, tolerance):
        """Test that discrim point estimates match sensR."""
        if golden_discrim_data is None:
            pytest.skip("Golden data not available")

        for case in golden_discrim_data["test_cases"]:
            inp = case["input"]
            expected = case["estimates"]

            result = discrim(
                correct=inp["correct"], total=inp["total"], method=inp["method"]
            )

            # Check point estimates
            assert result.pc == pytest.approx(expected["pc"], rel=1e-4), (
                f"pc mismatch for {inp}"
            )
            assert result.pd == pytest.approx(expected["pd"], rel=1e-3), (
                f"pd mismatch for {inp}"
            )
            assert result.d_prime == pytest.approx(expected["d_prime"], rel=1e-2), (
                f"d_prime mismatch for {inp}"
            )

    @pytest.mark.parametrize("statistic", ["exact", "wald", "likelihood", "score"])
    def test_discrim_intervals_match_sensr(self, golden_discrim_data, statistic):
        for case in golden_discrim_data["test_cases"]:
            fit = discrim(**case["input"], statistic=statistic)
            expected = case["intervals_by_statistic"][statistic]
            for parameter, limits in expected.items():
                np.testing.assert_allclose(
                    fit.confint(parameter=parameter), limits, rtol=0, atol=1e-6
                )
            assert fit.p_value == pytest.approx(case["p_values"][statistic], abs=1e-9)

    def test_discrim_std_errors_match_sensr(self, golden_discrim_data, tolerance):
        """Test that discrim standard errors match sensR."""
        if golden_discrim_data is None:
            pytest.skip("Golden data not available")

        for case in golden_discrim_data["test_cases"]:
            inp = case["input"]
            expected = case["std_errors"]

            # Skip cases where SE is NA (at or below chance)
            if expected["d_prime"] is None or np.isnan(expected["d_prime"]):
                continue

            result = discrim(
                correct=inp["correct"], total=inp["total"], method=inp["method"]
            )

            assert result.se_pc == pytest.approx(expected["pc"], rel=1e-3), (
                f"se_pc mismatch for {inp}"
            )
            assert result.se_d_prime == pytest.approx(expected["d_prime"], rel=0.1), (
                f"se_d_prime mismatch for {inp}"
            )

    def test_discrim_p_values_match_sensr(self, golden_discrim_data, tolerance):
        """Test that discrim p-values match sensR for different statistics."""
        if golden_discrim_data is None:
            pytest.skip("Golden data not available")

        for case in golden_discrim_data["test_cases"]:
            inp = case["input"]
            expected_p = case["p_values"]

            # Test exact statistic
            result_exact = discrim(
                correct=inp["correct"],
                total=inp["total"],
                method=inp["method"],
                statistic="exact",
            )
            # Use abs tolerance for small p-values due to rounding in R output
            assert result_exact.p_value == pytest.approx(
                expected_p["exact"], rel=1e-2, abs=1e-4
            ), f"exact p-value mismatch for {inp}"

            # Test wald statistic
            result_wald = discrim(
                correct=inp["correct"],
                total=inp["total"],
                method=inp["method"],
                statistic="wald",
            )
            # Wald can differ more due to approximation
            assert result_wald.p_value == pytest.approx(
                expected_p["wald"], rel=0.1, abs=1e-4
            ), f"wald p-value mismatch for {inp}"


class TestRescaleValidation:
    """Validate rescale against sensR rescale()."""

    def test_rescale_matches_sensr(self, golden_rescale_data, tolerance):
        """Test that rescale matches sensR rescale()."""
        if golden_rescale_data is None:
            pytest.skip("Golden data not available")

        for case in golden_rescale_data["test_cases"]:
            inp = case["input"]
            expected = case["output"]

            # Call rescale with appropriate input
            if inp["type"] == "pc":
                result = rescale(pc=inp["value"], method=inp["method"])
            elif inp["type"] == "pd":
                result = rescale(pd=inp["value"], method=inp["method"])
            else:
                result = rescale(d_prime=inp["value"], method=inp["method"])

            # Use looser tolerance for hexad/twofive
            if inp["method"] in ("hexad", "twofive", "twofivef"):
                rtol = 0.1
            else:
                rtol = 1e-3

            assert result.pc == pytest.approx(expected["pc"], rel=rtol), (
                f"rescale pc mismatch for {inp}"
            )
            assert result.pd == pytest.approx(expected["pd"], rel=rtol), (
                f"rescale pd mismatch for {inp}"
            )
            assert result.d_prime == pytest.approx(expected["d_prime"], rel=rtol), (
                f"rescale d_prime mismatch for {inp}"
            )


def test_golden_fixture_has_versioned_sensr_provenance(golden_sensr):
    metadata = golden_sensr["metadata"]
    assert metadata["generated_by"] == "sensR"
    assert metadata["sensR_version"] == "1.5-5"
    assert re.fullmatch(r"[0-9a-f]{40}", metadata["sensR_commit"])
    assert golden_sensr["double_links"]["psy_fun"]["tetrad"]["expected_pc"]
    assert golden_sensr["twoac_power"]["exact_case"]["actual_alpha"] > 0
