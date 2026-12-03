"""Unit tests for src/ema_covariance.py: the three-stage EMA estimation of
h(t), gamma(t), and the reduced correlation matrix C_p(t) (paper App. B,
Eqs. 12-16, Eq. 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ema_covariance import (
    daily_reduced_matrices,
    estimate_h_gamma,
    reduced_correlation_matrix,
    unstack_matrix,
    weights_to_daily_arrays,
)


def _synthetic_5min_returns(n_days: int, bars_per_day: int, n_tickers: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_bars = n_days * bars_per_day
    timestamps = pd.date_range("2020-01-02", periods=n_bars, freq="5min", tz="UTC")
    data = rng.normal(0, 0.001, size=(n_bars, n_tickers))
    tickers = [f"T{i}" for i in range(n_tickers)]
    return pd.DataFrame(data, index=timestamps, columns=tickers)


def test_weights_to_daily_arrays_shape_and_order():
    factors = ["f0", "f1"]
    tickers = ["A", "B", "C"]
    dates = pd.date_range("2020-01-01", periods=2, freq="D")
    cols = pd.MultiIndex.from_product([factors, tickers])
    data = np.arange(2 * len(cols)).reshape(2, len(cols)).astype(float)
    weights = pd.DataFrame(data, index=dates, columns=cols)

    arrays = weights_to_daily_arrays(weights, factors, tickers)
    assert set(arrays) == {pd.Timestamp(d).normalize() for d in dates}
    for day, mat in arrays.items():
        assert mat.shape == (len(factors), len(tickers))


def _ny_trading_days(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Trading days as computed internally by estimate_h_gamma (New York
    calendar date of a UTC bar timestamp)."""
    return sorted(set(index.tz_convert("America/New_York").normalize().tz_localize(None)))


def test_estimate_h_gamma_gamma_diagonal_is_one():
    n_days, bars_per_day, n_tickers = 10, 8, 4
    returns = _synthetic_5min_returns(n_days, bars_per_day, n_tickers)
    factors = ["f0", "f1"]
    K, N = len(factors), n_tickers
    rng = np.random.default_rng(1)
    days = _ny_trading_days(returns.index)
    # Random but fixed-per-day factor weights (paper App. B, below Eq. 14).
    weights_by_day = {d: rng.normal(size=(K, N)) for d in days}

    h, gamma = estimate_h_gamma(returns, weights_by_day, factors, alpha_c=1.0 / 5, bars_per_day=bars_per_day)
    assert list(h.columns) == list(range(K * K))
    assert len(h) == len(days)
    # gamma_aa(t) = 1 by construction (paper Eq. 16, used directly in Exp. 2).
    for _, row in gamma.iterrows():
        mat = unstack_matrix(row.to_numpy(), K)
        np.testing.assert_allclose(np.diag(mat), 1.0, atol=1e-8)


def test_estimate_h_gamma_skips_days_without_weights():
    n_days, bars_per_day, n_tickers = 5, 4, 3
    returns = _synthetic_5min_returns(n_days, bars_per_day, n_tickers)
    factors = ["f0"]
    days = _ny_trading_days(returns.index)
    rng = np.random.default_rng(2)
    # Omit the first day: estimate_h_gamma must not raise and must only
    # return the days present in weights_by_day.
    weights_by_day = {d: rng.normal(size=(1, n_tickers)) for d in days[1:]}
    h, gamma = estimate_h_gamma(returns, weights_by_day, factors, alpha_c=1.0 / 5, bars_per_day=bars_per_day)
    assert len(h) == len(days) - 1


def test_reduced_correlation_matrix_symmetric_and_matches_formula():
    K = 4
    rng = np.random.default_rng(3)
    a = rng.normal(size=(K, K))
    h = a @ a.T + K * np.eye(K)
    b = rng.normal(size=(K, K))
    gamma_full = b @ b.T + K * np.eye(K)
    d = np.sqrt(np.diag(gamma_full))
    gamma = gamma_full / np.outer(d, d)  # gamma is a correlation matrix: gamma_aa = 1

    c_p = reduced_correlation_matrix(h.ravel(), gamma.ravel(), K)
    np.testing.assert_allclose(c_p, c_p.T, atol=1e-10)

    eigval, eigvec = np.linalg.eigh(gamma)
    gamma_inv_sqrt = eigvec @ np.diag(eigval ** -0.5) @ eigvec.T
    expected = gamma_inv_sqrt @ h @ gamma_inv_sqrt
    np.testing.assert_allclose(c_p, 0.5 * (expected + expected.T), atol=1e-8)


def test_daily_reduced_matrices_returns_one_matrix_per_day():
    K = 3
    rng = np.random.default_rng(4)
    days = pd.date_range("2020-01-01", periods=5, freq="D")
    h_rows, gamma_rows = {}, {}
    for day in days:
        a = rng.normal(size=(K, K))
        h_rows[day] = (a @ a.T).ravel()
        b = rng.normal(size=(K, K))
        g = b @ b.T + K * np.eye(K)
        d = np.sqrt(np.diag(g))
        gamma_rows[day] = (g / np.outer(d, d)).ravel()
    h = pd.DataFrame(h_rows).T
    gamma = pd.DataFrame(gamma_rows).T

    c_p_by_day = daily_reduced_matrices(h, gamma, K)
    assert set(c_p_by_day) == set(days)
    for mat in c_p_by_day.values():
        assert mat.shape == (K, K)
        np.testing.assert_allclose(mat, mat.T, atol=1e-10)
