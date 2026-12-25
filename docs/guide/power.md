# Power Analysis

Statistical power is the probability of correctly detecting a true difference when one exists. Proper power analysis is essential for designing effective sensory studies.

## Power Calculation

Calculate the power of a planned study:

```python
from senspy import dprime_power

# Power for triangle test
power = dprime_power(
    d_prime_a=1.0,      # Expected effect size
    sample_size=100,  # Sample size
    method="triangle",
    alpha=0.05        # Significance level
)
print(f"Power: {power:.1%}")
```

### Using Proportion Discriminating

You can also specify the effect size as proportion discriminating (Pd):

```python
from senspy import discrim_power

power = discrim_power(pd_a=0.25, sample_size=100, p_guess=1 / 3, alpha=0.05)
```

## Sample Size Calculation

Determine the required sample size to achieve a target power:

```python
from senspy import dprime_sample_size

# Required N for 80% power
n = dprime_sample_size(
    d_prime_a=1.0,
    method="triangle",
    target_power=0.80,
    alpha=0.05
)
print(f"Required N: {n}")
```

## Visualizing Power

```python
import numpy as np
from senspy import dprime_power, plot_power_curve

# Calculate power across effect sizes
d_values = np.linspace(0, 3, 50)
powers = [dprime_power(d_prime_a=d, sample_size=100, method="triangle")
          for d in d_values]

fig = plot_power_curve(d_values, powers, target_power=0.8)
fig.show()
```

## Sample Size vs Power Curve

```python
import numpy as np
from senspy import dprime_sample_size, plot_sample_size_curve

# Calculate sample sizes for various power levels
powers = np.linspace(0.5, 0.95, 20)
sample_sizes = [dprime_sample_size(d_prime_a=1.0, method="triangle", target_power=p)
                for p in powers]

fig = plot_sample_size_curve(powers, sample_sizes)
fig.show()
```

## Protocol Comparison

Different protocols require different sample sizes for the same power:

```python
from senspy import dprime_sample_size

methods = ["triangle", "duotrio", "twoAFC", "tetrad"]
d_prime = 1.0

for method in methods:
    exact = dprime_sample_size(d_prime, method, target_power=0.8, statistic="exact")
    stable = dprime_sample_size(d_prime, method, target_power=0.8, statistic="stable_exact")
    print(f"{method:12s}: exact = {exact}, stable exact = {stable}")
```

For d-prime 1, 80% power and one-sided α = 0.05, the required sample sizes are:

| Protocol | Exact | Stable exact |
|-----------|------:|-------------:|
| Triangle | 202 | 220 |
| Duo-trio | 228 | 241 |
| 2-AFC | 23 | 26 |
| Tetrad | 61 | 65 |

The exact method finds the first sample size that reaches the power target. The stable exact method also requires each larger sample size to meet the target.

## Advanced: DOD Power Analysis

For Degree-of-Difference (DOD) studies, use Monte Carlo simulation:

```python
from senspy import dod_power

result = dod_power(
    d_primeA=1.5,
    sample_size=50,
    nsim=100,
    alpha=0.05,
    method_tau="equi_prob",
    random_state=42,
)
print(f"DOD Power: {result.power:.1%}")
```

## Guidelines

| Target Power | Typical Use |
|--------------|-------------|
| 0.80 | Standard research |
| 0.90 | Confirmatory studies |
| 0.95 | Critical decisions |

**Tips:**
- Always conduct power analysis before collecting data
- Consider the smallest meaningful effect size
- Account for potential dropouts (add 10-20% to calculated N)
- Use pilot data to estimate expected effect size
