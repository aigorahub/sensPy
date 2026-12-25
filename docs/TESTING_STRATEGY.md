# sensR to sensPy testing strategy

sensPy runs unit tests and compares results with committed fixtures from sensR.
The CI test suite requires only Python. Developers can regenerate the fixtures
and run additional comparisons with a local sensR installation.

## Test layout

- `tests/test_*.py` covers individual functions, edge cases, and workflows. Model
  tests also use the sensR fixture where reference values are available.
- `tests/test_sensr_validation.py` checks the psychometric links, discrimination
  estimates, confidence intervals, p-values, and scale conversions.
- `tests/fixtures/golden_sensr.json` holds reference results and records the
  sensR version and Git commit that generated them.
- `scripts/generate_golden_data.R` writes the fixture relative to the script.
  `scripts/validate_vs_sensR.py` compares Python and R directly and exits
  nonzero on a failed comparison or R error.

## Running tests

```bash
python -m pytest tests/ -m "not rpy2"
python -m pytest tests/test_sensr_validation.py
```

The fixture tests use absolute tolerances of `1e-6` for link probabilities
and derivatives, `1e-5` for inverse links, and `1e-6` for discrimination
confidence intervals. Optimized model fits have model-specific tolerances
because R and Python use different optimizers. Individual tests specify those
criteria, including relative tolerances of `1e-3` to `1e-2` for some estimates.

## Regenerating fixtures

Install sensR 1.5-5 from the reference commit into an isolated R library.
From the sensR checkout at that commit, run:

```bash
mkdir -p /tmp/sensr-audit-rlib
R CMD INSTALL -l /tmp/sensr-audit-rlib .
git rev-parse HEAD > /tmp/sensr-audit-rlib/sensR.sha
```

From the sensPy checkout, run:

```bash
R_LIBS_USER=/tmp/sensr-audit-rlib Rscript scripts/generate_golden_data.R
R_LIBS_USER=/tmp/sensr-audit-rlib python scripts/validate_vs_sensR.py
python -m pytest tests/test_sensr_validation.py
```

Regenerate after an intentional change to the reference implementation.
Review the fixture diff alongside the resulting changes in Python.
