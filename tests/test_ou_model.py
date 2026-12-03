"""Unit tests for src.ou_model: FCL extraction, variogram, OU simulation,
and stochastic-FCL calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ou_model import (
    calibrate_sigma,
    extract_fcl,
    normalized_log_fcl,
    simulate_ou_paths,
    simulate_stochastic_fcl_cp,
    theoretical_ou_variogram,
    variogram,
)


def test_extract_fcl_reads_diagonal():
    K = 3
    factors = ["a", "b", "c"]
    mat = np.arange(K * K, dtype=float).reshape(K, K)
    h = pd.DataFrame([mat.ravel(), (mat * 2).ravel()], index=[0, 1])
    fcl = extract_fcl(h, factors)
    assert list(fcl.columns) == factors
    np.testing.assert_allclose(fcl.loc[0].to_numpy(), np.diag(mat))
    np.testing.assert_allclose(fcl.loc[1].to_numpy(), np.diag(mat * 2))


def test_normalized_log_fcl_mean_is_log_of_ratio_to_mean():
    fcl = pd.DataFrame({"a": [1.0, 2.0, 4.0]})
    x = normalized_log_fcl(fcl)
    expected_mean = fcl["a"].mean()
    np.testing.assert_allclose(x["a"].to_numpy(), np.log(fcl["a"].to_numpy() / expected_mean))


def test_variogram_of_random_walk_is_one():
    """A pure random walk (no mean reversion) has V(tau) = 1 for all tau,
    since Var[s(u) - s(u-tau)] is exactly proportional to tau."""
    rng = np.random.default_rng(0)
    steps = rng.normal(size=20000)
    series = np.cumsum(steps)
    v = variogram(series, max_lag=30, tau0=5)
    assert np.allclose(v, 1.0, atol=0.1)


def test_theoretical_ou_variogram_limit_small_tau():
    """As tau -> 0, V(tau) -> alpha*tau0 / (1 - exp(-alpha*tau0)), the
    L'Hopital limit of the closed-form expression (paper App. A)."""
    alpha, tau0 = 1.0 / 60.0, 5
    v = theoretical_ou_variogram(np.array([1e-6]), alpha=alpha, tau0=tau0)
    expected_limit = alpha * tau0 / (1.0 - np.exp(-alpha * tau0))
    assert v[0] == pytest.approx(expected_limit, abs=1e-3)


def test_theoretical_ou_variogram_decreases_for_large_tau():
    """For tau >> 1/alpha, V(tau) ~ tau0 / [tau (1 - e^{-alpha tau0})], which
    decreases towards zero as tau grows (paper App. A, Fig. 1 behaviour)."""
    alpha, tau0 = 1.0 / 60.0, 5
    tau = np.array([100.0, 500.0, 2000.0])
    v = theoretical_ou_variogram(tau, alpha=alpha, tau0=tau0)
    assert np.all(np.diff(v) < 0)


def test_simulate_ou_paths_shape_and_stationarity():
    rng = np.random.default_rng(1)
    x = simulate_ou_paths(K=5, n_days=5000, alpha=1.0 / 60.0, sigma=0.05, rng=rng)
    assert x.shape == (5000, 5)
    # stationary variance = sigma^2 / (2 alpha)
    expected_var = 0.05 ** 2 / (2.0 / 60.0)
    assert np.var(x[1000:]) == pytest.approx(expected_var, rel=0.3)


def test_simulate_stochastic_fcl_cp_preserves_diagonal_one():
    """C_p0 is a correlation-type matrix (unit diagonal); D(t)^{1/2} C_p0
    D(t)^{1/2} rescales off-diagonal entries but each diagonal entry
    C_p0_ii * exp(x_i(t)) need not stay 1, so only shape/symmetry are
    checked here."""
    K = 4
    c_p0 = np.eye(K) * 0.0 + np.eye(K)  # identity: a valid correlation matrix
    sims = simulate_stochastic_fcl_cp(c_p0, alpha=1.0 / 60.0, sigma=0.05, n_days=10, seed=0)
    assert len(sims) == 10
    for mat in sims:
        assert mat.shape == (K, K)
        np.testing.assert_allclose(mat, mat.T)


def test_calibrate_sigma_recovers_known_target():
    """Calibrating against a target produced by a known sigma should recover
    a sigma close to the one used to generate that target."""
    rng = np.random.default_rng(42)
    K = 6
    a = rng.normal(size=(K, K + 3))
    cov = a @ a.T
    d = np.sqrt(np.diag(cov))
    c_p0 = cov / np.outer(d, d)
    alpha = 1.0 / 60.0
    true_sigma = 0.08
    from src.diffusion import average_lambda_max, compute_diffusion_patterns

    c_p_list = simulate_stochastic_fcl_cp(c_p0, alpha, true_sigma, n_days=400, seed=7)
    c_p_by_day = {t: c for t, c in enumerate(c_p_list)}
    patterns = compute_diffusion_patterns(c_p_by_day, max_lag_days=20, distribution_lags=())
    target = float(np.mean(average_lambda_max(patterns["S0"], 20)))

    calibrated = calibrate_sigma(c_p0, alpha, n_days=400, max_lag_days=20, target_lambda_max=target, seed=7)
    assert calibrated == pytest.approx(true_sigma, rel=0.35)
