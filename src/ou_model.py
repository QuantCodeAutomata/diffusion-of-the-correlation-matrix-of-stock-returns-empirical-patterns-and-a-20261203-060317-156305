"""Factor Correlation Level (FCL) dynamics, normalised variogram, Ornstein-
Uhlenbeck fitting, and the stochastic-FCL model simulation (paper Sec. 3,
App. A and App. C).

Custom implementation: the paper's normalised-variogram diagnostic and the
stochastic-FCL model (rescaling a fixed unconditional matrix by independent
log-OU factor volatilities) are specific to this paper and not provided by a
general time-series or risk-model library (``arch`` fits GARCH-type
conditional variances, not this diffusion/variogram diagnostic; ``hmmlearn``
/ ``statsmodels`` do not implement this particular OU-on-log-FCL
construction).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.config import ALPHA_C_INV_DAYS


def extract_fcl(h: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """Daily Factor Correlation Level lambda_i^0(t) = h_ii(t) / gamma_ii(t)
    (paper Sec. 3). Since gamma_ii(t) = 1 by construction (Eq. 16
    normalisation), this is simply the diagonal of h(t).

    Parameters
    ----------
    h : DataFrame (date x K*K), as returned by
        ``src.ema_covariance.estimate_h_gamma`` (row-major flattened K x K).
    factors : list of K factor names, in the row/column order of h.
    """
    K = len(factors)
    diag_idx = [i * K + i for i in range(K)]
    fcl = h.iloc[:, diag_idx].copy()
    fcl.columns = factors
    return fcl


def normalized_log_fcl(fcl: pd.DataFrame) -> pd.DataFrame:
    """x_i(t) = ln(lambda_i^0(t) / lambda_bar_i^0), lambda_bar_i^0 = sample
    mean of lambda_i^0(t) (paper Sec. 3)."""
    lambda_bar = fcl.mean(axis=0)
    return np.log(fcl.div(lambda_bar, axis=1))


def variogram(series: np.ndarray, max_lag: int, tau0: int = ALPHA_C_INV_DAYS) -> np.ndarray:
    """Normalised variogram V(tau) = Var[s(u) - s(u-tau)] / [(tau/tau0) *
    Var[s(u) - s(u-tau0)]] (paper App. A), for tau = 1,...,max_lag.

    ``series`` is a single factor's x_i(t), one-dimensional, in chronological
    order with no gaps (trading-day index).
    """
    series = np.asarray(series, dtype=float)
    var_tau0 = np.var(series[tau0:] - series[:-tau0], ddof=0)
    out = np.full(max_lag, np.nan)
    for tau in range(1, max_lag + 1):
        diffs = series[tau:] - series[:-tau]
        var_tau = np.var(diffs, ddof=0)
        out[tau - 1] = var_tau / ((tau / tau0) * var_tau0)
    return out


def theoretical_ou_variogram(tau: np.ndarray, alpha: float, tau0: int = ALPHA_C_INV_DAYS) -> np.ndarray:
    """Variogram of an Ornstein-Uhlenbeck process observed without filtering
    (paper App. A): V(tau) = tau0 (1 - e^{-alpha tau}) / [tau (1 - e^{-alpha
    tau0})]."""
    tau = np.asarray(tau, dtype=float)
    return tau0 * (1.0 - np.exp(-alpha * tau)) / (tau * (1.0 - np.exp(-alpha * tau0)))


def simulate_ou_paths(
    K: int,
    n_days: int,
    alpha: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """K independent discretised OU processes dx_i = -alpha x_i dt + sigma
    dB_i, Euler step of one trading day (paper Sec. 3, App. C):
        x_i(t+1) = (1 - alpha) x_i(t) + sigma eps_i(t),  eps_i ~ N(0, 1),
    started from the stationary distribution N(0, sigma^2 / (2 alpha)).

    Returns an (n_days, K) array of x_i(t).
    """
    stationary_std = sigma / np.sqrt(2.0 * alpha)
    x = np.empty((n_days, K))
    x[0] = rng.normal(0.0, stationary_std, size=K)
    for t in range(1, n_days):
        x[t] = (1.0 - alpha) * x[t - 1] + sigma * rng.normal(size=K)
    return x


def simulate_stochastic_fcl_cp(
    c_p0: np.ndarray,
    alpha: float,
    sigma: float,
    n_days: int,
    seed: int,
) -> list[np.ndarray]:
    """Simulate the stochastic-FCL model C_p^sim(t) = D(t)^{1/2} C_p0
    D(t)^{1/2}, D(t) = diag(exp(x_1(t)),...,exp(x_K(t))) (paper Sec. 3, Eq.
    below Table 1 / App. C). ``c_p0`` is the unconditional matrix (NOT
    diagonal: the factors are correlated), so rescaling the factor variances
    changes both the eigenvalues and the eigenvectors of C_p^sim(t).
    """
    K = c_p0.shape[0]
    rng = np.random.default_rng(seed)
    x = simulate_ou_paths(K, n_days, alpha, sigma, rng)
    d_sqrt = np.exp(0.5 * x)  # (n_days, K), sqrt of diag(exp(x_i))
    return [np.outer(d_sqrt[t], d_sqrt[t]) * c_p0 for t in range(n_days)]


def calibrate_sigma(
    c_p0: np.ndarray,
    alpha: float,
    n_days: int,
    max_lag_days: int,
    target_lambda_max: float,
    seed: int,
    sigma_bounds: tuple[float, float] = (1e-4, 1.0),
) -> float:
    """Find sigma such that the average over tau=1,...,max_lag_days of
    |lambda|max(tau) for the raw increment S^0 of the simulated stochastic-FCL
    model equals ``target_lambda_max`` (paper Sec. 3, calibration: target =
    7.57), via ``scipy.optimize.brentq`` root-finding.
    """
    from src.diffusion import average_lambda_max, compute_diffusion_patterns

    def objective(sigma: float) -> float:
        c_p_list = simulate_stochastic_fcl_cp(c_p0, alpha, sigma, n_days, seed)
        c_p_by_day = {t: c for t, c in enumerate(c_p_list)}
        patterns = compute_diffusion_patterns(c_p_by_day, max_lag_days, distribution_lags=())
        avg = np.mean(average_lambda_max(patterns["S0"], max_lag_days))
        return avg - target_lambda_max

    return float(brentq(objective, *sigma_bounds, xtol=1e-4))
