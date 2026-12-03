"""Diffusion patterns of the reduced correlation matrix C_p(t): the three
increment matrices S^0, S^1, S^2, the largest-eigenvalue curve |lambda|max(tau),
the eigenvalue distributions rho_tau(lambda), and the effective number of
directions N_eff (paper Sec. 2.2, Eqs. 2-6).

Custom implementation: this is the paper's own diagnostic (not a standard
risk-model or RMT quantity available in a library), implemented directly
from Eqs. (2)-(6).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def corr_cov(matrix: np.ndarray) -> np.ndarray:
    """CorrCov(M)_ij = M_ij / sqrt(M_ii M_jj) (paper Eq. 4).

    ``matrix`` is ``O^T(t) C_p(t+tau) O(t)``, a similarity transform of the
    positive semi-definite matrix ``C_p(t+tau)`` by the orthogonal matrix
    ``O(t)``, so its diagonal is mathematically non-negative. Floating-point
    rounding can still produce diagonal entries of order 1e-12 or smaller
    that are negative; clip them to a small positive floor rather than
    propagating NaN into the eigenvalue decomposition.
    """
    diag = np.clip(np.diag(matrix), 1e-12, None)
    norm = np.sqrt(np.outer(diag, diag))
    return matrix / norm


def diagonalize(c_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (ascending, as returned by eigh) and eigenvectors of a
    symmetric reduced correlation matrix (paper Sec. 2.1, below Eq. 1)."""
    eigval, eigvec = np.linalg.eigh(c_p)
    return eigval, eigvec


def increment_matrices(
    c_p_t: np.ndarray,
    c_p_t_tau: np.ndarray,
    O_t: np.ndarray,
    Omega_t: np.ndarray,
    Omega_t_tau: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """S^0, S^1, S^2 increment matrices between day t and day t+tau, expressed
    in the eigenbasis O(t) of day t (paper Eqs. 2-4).

    Parameters
    ----------
    c_p_t, c_p_t_tau : (K, K) reduced correlation matrices at t and t+tau.
    O_t : (K, K) eigenvectors of C_p(t), columns = eigenvectors (eigh order,
        ascending).
    Omega_t, Omega_t_tau : (K,) own eigenvalues of C_p(t) and C_p(t+tau)
        respectively (each from its own diagonalisation, both sorted the
        same way by ``numpy.linalg.eigh``, so that index k always refers to
        the k-th eigenvalue in ascending order on both days -- implementation
        note: "the ratio Omega(t)/Omega(t+tau) is element-wise division of
        diagonal matrices").
    """
    K = c_p_t.shape[0]

    # S^0(t,tau) = O^T(t) [C_p(t+tau) - C_p(t)] O(t)   (Eq. 2, raw increment)
    s0 = O_t.T @ (c_p_t_tau - c_p_t) @ O_t

    # Rotate C_p(t+tau) into the eigenbasis of day t:
    rotated = O_t.T @ c_p_t_tau @ O_t

    # S^1(t,tau) = (Omega(t)/Omega(t+tau))^{1/2} O^T(t) C_p(t+tau) O(t)
    #              (Omega(t)/Omega(t+tau))^{1/2} - Omega(t)         (Eq. 3)
    omega_t_safe = np.clip(Omega_t, 1e-10, None)
    omega_t_tau_safe = np.clip(Omega_t_tau, 1e-10, None)
    ratio_sqrt = np.sqrt(omega_t_safe / omega_t_tau_safe)
    s1 = np.outer(ratio_sqrt, ratio_sqrt) * rotated - np.diag(Omega_t)

    # S^2(t,tau) = CorrCov[O^T(t) C_p(t+tau) O(t)] - I                (Eq. 4)
    s2 = corr_cov(rotated) - np.eye(K)

    return s0, s1, s2


def largest_abs_eigenvalue(matrix: np.ndarray) -> float:
    """|lambda|max of a symmetric matrix (paper Eq. 5)."""
    eigval = np.linalg.eigvalsh(matrix)
    return float(np.max(np.abs(eigval)))


def n_eff(matrix: np.ndarray) -> float:
    """Effective number of directions N_eff = (sum|lambda_k|)^2 / sum(lambda_k^2)
    (paper Eq. 6)."""
    eigval = np.linalg.eigvalsh(matrix)
    abs_sum = np.sum(np.abs(eigval))
    sq_sum = np.sum(eigval ** 2)
    if sq_sum == 0:
        return 0.0
    return float(abs_sum ** 2 / sq_sum)


@dataclass
class DiffusionResults:
    """Container for the diffusion patterns of one increment type, pooled
    over all valid (t, tau) pairs of the sample."""

    lambda_max_by_tau: dict[int, list[float]] = field(default_factory=dict)
    eigenvalues_by_tau: dict[int, list[float]] = field(default_factory=dict)
    n_eff_by_tau: dict[int, list[float]] = field(default_factory=dict)


def compute_diffusion_patterns(
    c_p_by_day: dict,
    max_lag_days: int,
    distribution_lags: tuple[int, ...],
) -> dict[str, DiffusionResults]:
    """Compute S^0, S^1, S^2 diffusion patterns over the whole sample
    (paper Sec. 2.2): |lambda|max(tau) averaged over t, eigenvalue
    distributions pooled over t at selected lags, and N_eff(t, tau).

    Parameters
    ----------
    c_p_by_day : dict date -> (K, K) reduced correlation matrix, in
        chronological order.
    """
    days = sorted(c_p_by_day)
    eig_cache = {day: diagonalize(c_p_by_day[day]) for day in days}

    results = {kind: DiffusionResults() for kind in ("S0", "S1", "S2")}
    for tau in range(1, max_lag_days + 1):
        for kind in results:
            results[kind].lambda_max_by_tau[tau] = []
            results[kind].n_eff_by_tau[tau] = []
            if tau in distribution_lags:
                results[kind].eigenvalues_by_tau[tau] = []

        for i in range(len(days) - tau):
            day_t, day_t_tau = days[i], days[i + tau]
            Omega_t, O_t = eig_cache[day_t]
            Omega_t_tau, _ = eig_cache[day_t_tau]
            s0, s1, s2 = increment_matrices(
                c_p_by_day[day_t], c_p_by_day[day_t_tau], O_t, Omega_t, Omega_t_tau
            )
            for kind, mat in zip(("S0", "S1", "S2"), (s0, s1, s2)):
                results[kind].lambda_max_by_tau[tau].append(largest_abs_eigenvalue(mat))
                results[kind].n_eff_by_tau[tau].append(n_eff(mat))
                if tau in distribution_lags:
                    results[kind].eigenvalues_by_tau[tau].extend(
                        np.linalg.eigvalsh(mat).tolist()
                    )
    return results


def average_lambda_max(results: DiffusionResults, max_lag_days: int) -> np.ndarray:
    """|lambda|max(tau), averaged over t, as an array indexed tau=1..max_lag_days."""
    return np.array([
        np.mean(results.lambda_max_by_tau[tau]) for tau in range(1, max_lag_days + 1)
    ])


def mean_n_eff(results: DiffusionResults, max_lag_days: int) -> np.ndarray:
    """N_eff(tau), averaged over t (paper Eq. 6)."""
    return np.array([
        np.mean(results.n_eff_by_tau[tau]) for tau in range(1, max_lag_days + 1)
    ])
