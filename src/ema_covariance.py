"""Estimation of the conditional matrices h(t) and gamma(t), and of the
reduced correlation matrix C_p(t), from five-minute factor-portfolio returns
(paper Sec. 2.1, Eq. 1, and App. B, Eqs. 12-16).

Custom implementation: the three-stage EMA filtering scheme of Valeyre et al.
(2019) is a specific, non-standard estimator (two different EMA frequencies,
then projection onto factor portfolios, then a third EMA) that is not
provided by a general covariance-estimation library (e.g. ``arch`` only
offers EWMA at a single frequency); it is implemented here from the paper's
equations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ALPHA_C, BARS_PER_DAY


def weights_to_daily_arrays(
    weights: pd.DataFrame, factors: list[str], tickers: list[str]
) -> dict[pd.Timestamp, np.ndarray]:
    """Convert a (date x MultiIndex[factor, ticker]) weight frame, as produced
    by ``src.factors.build_factor_weights``, into a dict date -> (K, N) array
    aligned with ``factors`` and ``tickers``, as required by
    :func:`estimate_h_gamma`."""
    out = {}
    for day, row in weights.iterrows():
        mat = row.unstack(level=0).reindex(index=tickers, columns=factors).fillna(0.0)
        out[pd.Timestamp(day).normalize()] = mat.to_numpy().T  # (K, N)
    return out


def estimate_h_gamma(
    stock_returns_5min: pd.DataFrame,
    weights_by_day: dict[pd.Timestamp, np.ndarray],
    factors: list[str],
    alpha_c: float = ALPHA_C,
    bars_per_day: int = BARS_PER_DAY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily conditional matrices h(t) and gamma(t) (paper App. B, Eqs. 12-16).

    Parameters
    ----------
    stock_returns_5min : DataFrame (timestamp x ticker)
        Five-minute stock returns r_i(t), DatetimeIndex.
    weights_by_day : dict date -> (K, N) array
        Daily maximum-variance factor-portfolio weights omega_ai(t), rows
        indexed by ``factors`` and columns aligned with
        ``stock_returns_5min.columns`` (paper App. B, below Eq. 14).
    factors : list of K factor names, matching the row order of
        ``weights_by_day``.

    Returns
    -------
    (h, gamma) : DataFrames indexed by trading day, columns = flattened K*K
        (row-major) entries of h_ab(t) and gamma_ab(t). Use
        :func:`unstack_matrix` to recover the K x K matrix of a given day.
    """
    # stock_returns_5min.index is the raw UTC bar timestamp; convert to the
    # New York trading date (tz-naive) so that daily grouping matches the
    # trading-day keys used by weights_by_day (built from the same NY date,
    # see data.data_loader._tidy and src.factors.build_factor_weights).
    index = stock_returns_5min.index
    if index.tz is not None:
        dates = index.tz_convert("America/New_York").normalize().tz_localize(None)
    else:
        dates = index.normalize()
    unique_days = pd.DatetimeIndex(sorted(set(dates)))
    N = stock_returns_5min.shape[1]
    K = len(factors)

    decay_5min = 1.0 - alpha_c / bars_per_day   # Eq. 12
    decay_daily = 1.0 - alpha_c                  # Eq. 13, 15

    E = np.zeros((N, N))         # five-minute EMA of r_i r_j, Eq. 12
    E_tilde = np.zeros((N, N))   # daily EMA of E, Eq. 13 (stock level)
    Eh_tilde = np.zeros((K, K))  # daily EMA of the factor-projected h-numerator, Eq. 15
    Eg_tilde = np.zeros((K, K))  # daily EMA of the factor-projected gamma-numerator, Eq. 15

    h_days: dict[pd.Timestamp, np.ndarray] = {}
    gamma_days: dict[pd.Timestamp, np.ndarray] = {}

    returns_by_day = stock_returns_5min.groupby(dates)
    for day in unique_days:
        if day not in weights_by_day:
            continue
        omega = weights_by_day[day]  # (K, N)
        day_returns = returns_by_day.get_group(day).to_numpy()
        for row in day_returns:
            row = np.nan_to_num(row)
            E = decay_5min * E + alpha_c * np.outer(row, row)       # Eq. 12
        E_tilde = decay_daily * E_tilde + alpha_c * E                # Eq. 13

        E_ab_h = omega @ E_tilde @ omega.T                             # Eq. 14
        E_ab_gamma = omega @ np.diag(np.diag(E_tilde)) @ omega.T       # Eq. 14

        Eh_tilde = decay_daily * Eh_tilde + alpha_c * E_ab_h           # Eq. 15
        Eg_tilde = decay_daily * Eg_tilde + alpha_c * E_ab_gamma       # Eq. 15

        norm = np.sqrt(np.outer(np.diag(Eg_tilde), np.diag(Eg_tilde)))
        norm[norm == 0] = np.nan
        h_days[day] = Eh_tilde / norm                                  # Eq. 16
        gamma_days[day] = Eg_tilde / norm                              # Eq. 16

    h = pd.DataFrame({day: mat.ravel() for day, mat in h_days.items()}).T
    gamma = pd.DataFrame({day: mat.ravel() for day, mat in gamma_days.items()}).T
    h.index.name = gamma.index.name = "date"
    h.attrs["factors"] = gamma.attrs["factors"] = factors
    return h, gamma


def unstack_matrix(flat_row: np.ndarray, K: int) -> np.ndarray:
    """Reshape a (K*K,)-flattened day back into its K x K matrix."""
    return flat_row.reshape(K, K)


def reduced_correlation_matrix(h_flat: np.ndarray, gamma_flat: np.ndarray, K: int) -> np.ndarray:
    """C_p(t) = gamma^{-1/2}(t) h(t) gamma^{-1/2}(t) (paper Eq. 1)."""
    h = unstack_matrix(h_flat, K)
    gamma = unstack_matrix(gamma_flat, K)
    eigval, eigvec = np.linalg.eigh(gamma)
    eigval = np.clip(eigval, 1e-10, None)
    gamma_inv_sqrt = eigvec @ np.diag(eigval ** -0.5) @ eigvec.T
    c_p = gamma_inv_sqrt @ h @ gamma_inv_sqrt
    return 0.5 * (c_p + c_p.T)  # enforce exact symmetry against round-off


def daily_reduced_matrices(h: pd.DataFrame, gamma: pd.DataFrame, K: int) -> dict[pd.Timestamp, np.ndarray]:
    """C_p(t) for every day in the sample (paper Eq. 1)."""
    return {
        day: reduced_correlation_matrix(h.loc[day].to_numpy(), gamma.loc[day].to_numpy(), K)
        for day in h.index
    }
