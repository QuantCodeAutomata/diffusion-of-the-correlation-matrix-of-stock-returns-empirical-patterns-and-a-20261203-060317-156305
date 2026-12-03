"""Unit tests for src.diffusion: increment matrices, |lambda|max, N_eff."""

import numpy as np
import pytest

from src.diffusion import (
    average_lambda_max,
    compute_diffusion_patterns,
    corr_cov,
    diagonalize,
    increment_matrices,
    largest_abs_eigenvalue,
    n_eff,
)


def _random_corr(k: int, rng: np.random.Generator) -> np.ndarray:
    """A random K x K correlation-type matrix (unit diagonal, symmetric,
    positive semi-definite)."""
    a = rng.normal(size=(k, k + 5))
    cov = a @ a.T
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def test_corr_cov_unit_diagonal():
    rng = np.random.default_rng(0)
    m = _random_corr(10, rng) * rng.uniform(0.5, 2.0)
    out = corr_cov(m)
    assert np.allclose(np.diag(out), 1.0)


def test_s0_eigenvalues_equal_difference_eigenvalues():
    """Implementation note: 'the eigenvalues of S^0 are the same as those of
    C_p(t+tau) - C_p(t)', since S^0 is an orthogonal-similarity transform."""
    rng = np.random.default_rng(1)
    k = 8
    c_t = _random_corr(k, rng)
    c_tau = _random_corr(k, rng)
    Omega_t, O_t = diagonalize(c_t)
    Omega_tau, _ = diagonalize(c_tau)
    s0, _, _ = increment_matrices(c_t, c_tau, O_t, Omega_t, Omega_tau)
    expected = np.linalg.eigvalsh(c_tau - c_t)
    actual = np.linalg.eigvalsh(s0)
    assert np.allclose(np.sort(expected), np.sort(actual), atol=1e-8)


def test_s1_reduces_to_identity_minus_omega_when_no_change():
    """If C_p(t+tau) = C_p(t), eigenvalues are unchanged, so the rescaling
    ratio is 1 and S^1 collapses to Omega(t) - Omega(t) = 0."""
    rng = np.random.default_rng(2)
    k = 6
    c_t = _random_corr(k, rng)
    Omega_t, O_t = diagonalize(c_t)
    _, s1, _ = increment_matrices(c_t, c_t, O_t, Omega_t, Omega_t)
    assert np.allclose(s1, 0.0, atol=1e-8)


def test_s2_diagonal_is_zero():
    """S^2 = CorrCov[...] - I always has a zero diagonal by construction."""
    rng = np.random.default_rng(3)
    k = 7
    c_t = _random_corr(k, rng)
    c_tau = _random_corr(k, rng)
    Omega_t, O_t = diagonalize(c_t)
    Omega_tau, _ = diagonalize(c_tau)
    _, _, s2 = increment_matrices(c_t, c_tau, O_t, Omega_t, Omega_tau)
    assert np.allclose(np.diag(s2), 0.0, atol=1e-8)


def test_largest_abs_eigenvalue_nonnegative():
    rng = np.random.default_rng(4)
    m = rng.normal(size=(5, 5))
    m = m + m.T
    val = largest_abs_eigenvalue(m)
    assert val >= 0
    assert val == pytest.approx(np.max(np.abs(np.linalg.eigvalsh(m))))


def test_n_eff_bounds():
    """N_eff in [1, K] for a K x K symmetric matrix (Cauchy-Schwarz bound);
    N_eff = K for a matrix proportional to the identity, N_eff = 1 for a
    rank-one matrix."""
    k = 10
    identity_like = np.eye(k) * 3.0
    assert n_eff(identity_like) == pytest.approx(k, rel=1e-6)

    rank_one = np.outer(np.ones(k), np.ones(k))
    assert n_eff(rank_one) == pytest.approx(1.0, rel=1e-6)

    rng = np.random.default_rng(5)
    m = _random_corr(k, rng)
    val = n_eff(m)
    assert 1.0 - 1e-6 <= val <= k + 1e-6


def test_n_eff_zero_matrix_handled():
    assert n_eff(np.zeros((4, 4))) == 0.0


def test_compute_diffusion_patterns_no_lookahead_and_shapes():
    """|lambda|max(tau) for tau only uses pairs (t, t+tau) with t+tau in the
    sample (no look-ahead beyond the available days), and lags 1..max_lag are
    all populated."""
    rng = np.random.default_rng(6)
    k = 5
    n_days = 20
    max_lag = 10
    days = list(range(n_days))
    c_p_by_day = {d: _random_corr(k, rng) for d in days}
    results = compute_diffusion_patterns(c_p_by_day, max_lag, (1, 5))

    for kind in ("S0", "S1", "S2"):
        res = results[kind]
        for tau in range(1, max_lag + 1):
            assert len(res.lambda_max_by_tau[tau]) == n_days - tau
            assert all(v >= 0 for v in res.lambda_max_by_tau[tau])
        assert set(res.eigenvalues_by_tau) == {1, 5}
        assert len(res.eigenvalues_by_tau[1]) == (n_days - 1) * k

    lam_max = average_lambda_max(results["S0"], max_lag)
    assert lam_max.shape == (max_lag,)
    assert np.all(lam_max >= 0)
