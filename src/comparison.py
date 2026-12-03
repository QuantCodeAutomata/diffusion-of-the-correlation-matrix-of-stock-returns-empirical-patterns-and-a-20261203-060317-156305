"""Comparison criteria between a model's simulated diffusion patterns and the
empirical measurements, and the mean-rank model comparison (paper Sec. 4,
Table 1 and the accompanying text).

Custom implementation of the paper's own comparison protocol: relative RMS
error on the |lambda|max(tau) curves and Kolmogorov-Smirnov distance on the
eigenvalue distributions (``scipy.stats.ks_2samp`` is used for the KS
statistic itself, which is a library function; the relative-error and
mean-rank aggregation are implemented here from the paper's description).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def relative_rms_error(simulated: np.ndarray, measured: np.ndarray) -> float:
    """RMS difference between a simulated and a measured |lambda|max(tau)
    curve, divided by the average of the measured curve (paper Sec. 4)."""
    simulated = np.asarray(simulated, dtype=float)
    measured = np.asarray(measured, dtype=float)
    rms = np.sqrt(np.mean((simulated - measured) ** 2))
    return float(rms / np.mean(measured))


def ks_distance(simulated: np.ndarray, measured: np.ndarray, rescale_unit_variance: bool = False) -> float:
    """Kolmogorov-Smirnov distance between pooled simulated and measured
    eigenvalues of the increment matrices at one time lag (paper Sec. 4).

    When ``rescale_unit_variance`` is True, both samples are first divided by
    their own standard deviation, so the KS distance compares only the shape
    of the two distributions, not their scale (paper Sec. 4, "KS distances
    after rescaling both samples to unit variance").
    """
    simulated = np.asarray(simulated, dtype=float)
    measured = np.asarray(measured, dtype=float)
    if rescale_unit_variance:
        simulated = simulated / np.std(simulated)
        measured = measured / np.std(measured)
    return float(ks_2samp(simulated, measured).statistic)


def mean_rank(criteria: pd.DataFrame) -> pd.Series:
    """Rank each model (rows) on each criterion (columns, lower is better),
    and return the mean rank per model (paper Sec. 4, Table 1 "mean rank"
    column)."""
    ranks = criteria.rank(axis=0, method="average")
    return ranks.mean(axis=1).sort_values()
