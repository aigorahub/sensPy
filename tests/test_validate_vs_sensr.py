"""Regression checks for fail-closed live sensR validation."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def validator():
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_vs_sensR.py"
    spec = spec_from_file_location("validate_vs_sensr", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("python_value", "r_value", "matches"),
    [
        (np.nan, "NA", True),
        (np.nan, "NaN", True),
        (np.inf, "Inf", True),
        (-np.inf, "-Inf", True),
        (np.inf, "-Inf", False),
        (np.inf, "NA", False),
        (0.5, "NA", False),
        (np.nan, "0.5", False),
        (1, "", False),
        (1, "unexpected output", False),
        (np.inf, "1e999", False),
    ],
)
def test_validator_requires_matching_numeric_values(validator, python_value, r_value,
                                                    matches):
    assert validator.compare("case", python_value, r_value) is matches
    assert validator.fail_count == int(not matches)
    assert validator.skip_count == 0


@pytest.mark.parametrize("response", ["", "1\n2", "1\n2\n3\n4", "1\n\n3"])
def test_validator_rejects_truncated_and_extra_r_values(validator, response):
    with pytest.raises(ValueError, match="Expected 3 R values"):
        validator.require_fields(response, 3)
