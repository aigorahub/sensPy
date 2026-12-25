"""
sensPy: Thurstonian Models for Sensory Discrimination in Python

A Python port of the R package sensR providing:
- Discrimination analysis (discrim, betabin, twoac, samediff, dod)
- Psychometric link functions for all standard protocols
- Power analysis and sample size calculation
- D-prime inference and comparison tools
- ROC/AUC analysis and visualization
"""

__version__ = "0.3.0"
__author__ = "Aigora"

# Core types and result classes
# A-Not-A protocol
from senspy.anota import ANotAResult, anota

# Beta-binomial model
from senspy.betabin import BetaBinomialResult, BetaBinomialSummary, betabin
from senspy.core.base import DiscrimResult, RescaleResult
from senspy.core.types import Alternative, Protocol, Statistic, parse_protocol

# Main analysis functions
from senspy.discrim import discrim

# Degree of Difference (DOD) model
from senspy.dod import (
    DODControl,
    DODFitResult,
    DODPowerResult,
    DODResult,
    dod,
    dod_fit,
    dod_power,
    dod_sim,
    optimal_tau,
    par2prob_dod,
)

# D-prime hypothesis tests
from senspy.dprime_tests import (
    DprimeCompareResult,
    DprimeTestResult,
    PosthocResult,
    dprime_compare,
    dprime_table,
    dprime_test,
    posthoc,
)

# Psychometric link functions
from senspy.links import (
    DoubleLinkResult,
    double_duotrio_link,
    double_tetrad_link,
    double_threeafc_link,
    double_triangle_link,
    double_twoafc_link,
    duotrio_link,
    # Double protocols
    get_double_link,
    get_link,
    hexad_link,
    psy_deriv,
    psy_fun,
    psy_inv,
    tetrad_link,
    threeafc_link,
    triangle_link,
    twoafc_link,
    twofive_link,
    twofivef_link,
)

# Plotting functions (Plotly-based)
from senspy.plotting import (
    plot_power_curve,
    plot_profile_likelihood,
    plot_psychometric,
    plot_psychometric_comparison,
    plot_roc,
    plot_sample_size_curve,
    plot_sdt_distributions,
)

# Power and sample size functions
from senspy.power import (
    discrim_power,
    discrim_sample_size,
    dprime_power,
    dprime_sample_size,
)

# Protocol-specific power functions
from senspy.protocol_power import TwoACPowerResult, samediff_power, twoac_power

# ROC, AUC, and Signal Detection Theory
from senspy.roc import AUCResult, ROCResult, auc, roc, sdt

# Same-Different protocol
from senspy.samediff import SameDiffResult, samediff

# Simulation functions
from senspy.simulation import SameDiffSimResult, discrim_sim, samediff_sim

# 2-AC protocol
from senspy.twoac import TwoACResult, twoac

# Utility functions
from senspy.utils import (
    delimit,
    find_critical,
    normal_pvalue,
    pc_to_pd,
    pd_to_pc,
    rescale,
)

__all__ = [
    # Version info
    "__version__",
    "__author__",
    # Core types
    "Protocol",
    "Statistic",
    "Alternative",
    "parse_protocol",
    # Result classes
    "DiscrimResult",
    "RescaleResult",
    # Link functions
    "psy_fun",
    "psy_inv",
    "psy_deriv",
    "get_link",
    "duotrio_link",
    "triangle_link",
    "twoafc_link",
    "threeafc_link",
    "tetrad_link",
    "hexad_link",
    "twofive_link",
    "twofivef_link",
    # Double protocol links
    "get_double_link",
    "double_twoafc_link",
    "double_duotrio_link",
    "double_triangle_link",
    "double_threeafc_link",
    "double_tetrad_link",
    "DoubleLinkResult",
    # Utilities
    "delimit",
    "normal_pvalue",
    "find_critical",
    "pc_to_pd",
    "pd_to_pc",
    "rescale",
    # Analysis functions
    "discrim",
    # Power and sample size
    "discrim_power",
    "dprime_power",
    "discrim_sample_size",
    "dprime_sample_size",
    # Beta-binomial model
    "betabin",
    "BetaBinomialResult",
    "BetaBinomialSummary",
    # 2-AC protocol
    "twoac",
    "TwoACResult",
    # Same-Different protocol
    "samediff",
    "SameDiffResult",
    # DOD model
    "dod",
    "dod_fit",
    "dod_sim",
    "dod_power",
    "DODResult",
    "DODFitResult",
    "DODControl",
    "DODPowerResult",
    "par2prob_dod",
    "optimal_tau",
    # D-prime hypothesis tests
    "dprime_test",
    "dprime_compare",
    "posthoc",
    "dprime_table",
    "DprimeTestResult",
    "DprimeCompareResult",
    "PosthocResult",
    # A-Not-A protocol
    "anota",
    "ANotAResult",
    # ROC, AUC, SDT
    "sdt",
    "roc",
    "auc",
    "ROCResult",
    "AUCResult",
    # Plotting
    "plot_roc",
    "plot_psychometric",
    "plot_psychometric_comparison",
    "plot_sdt_distributions",
    "plot_profile_likelihood",
    "plot_power_curve",
    "plot_sample_size_curve",
    # Simulation
    "discrim_sim",
    "samediff_sim",
    "SameDiffSimResult",
    # Protocol-specific power
    "samediff_power",
    "twoac_power",
    "TwoACPowerResult",
]
