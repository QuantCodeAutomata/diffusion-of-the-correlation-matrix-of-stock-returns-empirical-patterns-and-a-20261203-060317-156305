"""Unit tests for src/alt_models.py: the five alternative stochastic models
compared with the stochastic-FCL model and the empirical measurements
(paper Sec. 4, App. D)."""

from __future__ import annotations

import numpy as np
import pytest

from src.alt_models import (
    gram_schmidt_rows,
    simulate_gram_schmidt_path,
    simulate_kac_walk_path,
    simulate_sde_rotations_path,
    simulate_wishart_path,
    simulate_wright_fisher_path,
)

OMEGA0 = np.array([5.0, 3.0, 2.0, 1.0, 0.5])


def test_gram_schmidt_rows_are_orthonormal():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(6, 6))
    out = gram_schmidt_rows(v)
    gram = out @ out.T
    np.testing.assert_allclose(gram, np.eye(6), atol=1e-8)


def test_wishart_path_p_is_symmetric_with_correct_trace_scale():
    rng = np.random.default_rng(1)
    p_by_tau = simulate_wishart_path(sigma=0.05, omega0_sorted=OMEGA0, l_dof=30, path_days=10, rng=rng)
    assert set(p_by_tau) == set(range(1, 11))
    for p in p_by_tau.values():
        np.testing.assert_allclose(p, p.T, atol=1e-10)
    # At tau->small, sigma small: P(t,tau) should stay close to Omega_0 (small perturbation).
    np.testing.assert_allclose(p_by_tau[1], np.diag(OMEGA0), atol=1.0)


def test_wright_fisher_path_a_stays_a_correlation_matrix():
    rng = np.random.default_rng(2)
    p_by_tau = simulate_wright_fisher_path(
        u_per_day=0.001, omega0_sorted=OMEGA0, k_param=8.51, a_param=0.9,
        path_days=5, steps_per_day=4, rng=rng,
    )
    for p in p_by_tau.values():
        a = p / np.sqrt(np.outer(OMEGA0, OMEGA0))
        # A is a projected correlation matrix: unit diagonal, symmetric, PSD.
        np.testing.assert_allclose(np.diag(a), np.ones(len(OMEGA0)), atol=1e-6)
        np.testing.assert_allclose(a, a.T, atol=1e-8)
        eigval = np.linalg.eigvalsh(a)
        assert eigval.min() >= -1e-8


def test_gram_schmidt_model_p_eigenvalues_equal_omega0():
    rng = np.random.default_rng(3)
    p_by_tau = simulate_gram_schmidt_path(eps=0.02, omega0_sorted=OMEGA0, mu=0.01, path_days=5, rng=rng)
    for p in p_by_tau.values():
        eigval = np.sort(np.linalg.eigvalsh(p))
        np.testing.assert_allclose(eigval, np.sort(OMEGA0), atol=1e-6)


def test_kac_walk_model_p_eigenvalues_equal_omega0():
    rng = np.random.default_rng(4)
    p_by_tau = simulate_kac_walk_path(
        theta=0.1, omega0_sorted=OMEGA0, g_fraction=0.2, n_rotations=15, n_reversions=10,
        path_days=5, rng=rng,
    )
    for p in p_by_tau.values():
        eigval = np.sort(np.linalg.eigvalsh(p))
        np.testing.assert_allclose(eigval, np.sort(OMEGA0), atol=1e-6)


def test_sde_rotations_model_p_eigenvalues_equal_omega0():
    rng = np.random.default_rng(5)
    p_by_tau = simulate_sde_rotations_path(
        eps=0.025, omega0_sorted=OMEGA0, mu=0.02, path_days=5, steps_per_day=5, rng=rng,
    )
    for p in p_by_tau.values():
        eigval = np.sort(np.linalg.eigvalsh(p))
        np.testing.assert_allclose(eigval, np.sort(OMEGA0), atol=1e-6)


def test_models_raise_no_error_on_minimal_k():
    """K=2 is the smallest meaningful dimension; models must not crash."""
    omega0 = np.array([2.0, 1.0])
    rng = np.random.default_rng(6)
    p = simulate_gram_schmidt_path(eps=0.02, omega0_sorted=omega0, mu=0.01, path_days=2, rng=rng)
    assert len(p) == 2
