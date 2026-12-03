"""Five alternative stochastic models for the diffusion of the reduced
correlation matrix, compared with the stochastic-FCL model (Experiment 3)
and with the empirical measurements (Experiment 1) (paper Sec. 4, App. D,
Table 1): the Wishart process, the Wright-Fisher mean-reverting diffusion,
and three mean-reverting random walks on rotation matrices (Gram-Schmidt,
Kac, SDE on rotations).

Custom implementation: these five models and the paper's own comparison
protocol (relative RMS error on |lambda|max(tau), Kolmogorov-Smirnov distance
on eigenvalue distributions, mean rank) are specific to this paper; no
general portfolio-optimisation, risk-model or stochastic-process library
implements them (``scipy.optimize.brentq``, a library root-finder, is used
for calibration).

Every model is simulated on independent paths starting from the diagonal
matrix diag(Omega_0) (paper Sec. 4: "starting from the diagonal matrix
Omega_0, so initial eigenvectors are the canonical basis"), i.e. O(t) = I
and Omega(t) = Omega_0 on every path. :func:`diffusion_from_orbit` then
reuses :func:`src.diffusion.increment_matrices` with ``O_t = I`` and
``Omega_t = Omega_0`` for every model, so the three increment matrices
S^0, S^1, S^2 are computed identically to the empirical/stochastic-FCL
pipeline.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from src.diffusion import (
    DiffusionResults,
    diagonalize,
    increment_matrices,
    largest_abs_eigenvalue,
    n_eff,
)


def gram_schmidt_rows(v: np.ndarray) -> np.ndarray:
    """Orthonormalise the rows of ``v`` in place order, no row permutation
    (paper App. D.3, Gram-Schmidt walk), via modified Gram-Schmidt."""
    k = v.shape[0]
    out = v.astype(float).copy()
    for i in range(k):
        for j in range(i):
            out[i] -= (out[i] @ out[j]) * out[j]
        out[i] /= np.linalg.norm(out[i])
    return out


def diffusion_from_orbit(
    omega0_sorted: np.ndarray,
    p_by_tau: dict[int, np.ndarray],
    distribution_lags: tuple[int, ...],
) -> dict[str, DiffusionResults]:
    """S^0, S^1, S^2 of one simulated path against the common starting point
    diag(Omega_0) with canonical eigenbasis, for every tau key of
    ``p_by_tau`` (paper Sec. 4)."""
    K = len(omega0_sorted)
    identity = np.eye(K)
    c_p_t = np.diag(omega0_sorted)
    results = {kind: DiffusionResults() for kind in ("S0", "S1", "S2")}
    for tau, p in p_by_tau.items():
        omega_t_tau, _ = diagonalize(p)
        s0, s1, s2 = increment_matrices(c_p_t, p, identity, omega0_sorted, omega_t_tau)
        for kind, mat in zip(("S0", "S1", "S2"), (s0, s1, s2)):
            results[kind].lambda_max_by_tau.setdefault(tau, []).append(largest_abs_eigenvalue(mat))
            results[kind].n_eff_by_tau.setdefault(tau, []).append(n_eff(mat))
            if tau in distribution_lags:
                results[kind].eigenvalues_by_tau.setdefault(tau, []).extend(
                    np.linalg.eigvalsh(mat).tolist()
                )
    return results


def merge_diffusion_results(all_results: list[dict[str, DiffusionResults]]) -> dict[str, DiffusionResults]:
    """Pool the per-path :class:`DiffusionResults` of many simulated paths
    into one dict, as :func:`src.diffusion.compute_diffusion_patterns` does
    for the empirical (t, t+tau) pairs."""
    merged = {kind: DiffusionResults() for kind in ("S0", "S1", "S2")}
    for res in all_results:
        for kind in ("S0", "S1", "S2"):
            for tau, vals in res[kind].lambda_max_by_tau.items():
                merged[kind].lambda_max_by_tau.setdefault(tau, []).extend(vals)
            for tau, vals in res[kind].n_eff_by_tau.items():
                merged[kind].n_eff_by_tau.setdefault(tau, []).extend(vals)
            for tau, vals in res[kind].eigenvalues_by_tau.items():
                merged[kind].eigenvalues_by_tau.setdefault(tau, []).extend(vals)
    return merged


def calibrate_on_average_lambda_max(
    simulate_fn,
    param_bounds: tuple[float, float],
    n_calib_paths: int,
    path_days: int,
    omega0_sorted: np.ndarray,
    target: float,
    seed: int,
    xtol: float = 1e-4,
    maxiter: int = 100,
) -> float:
    """Find the model's single free parameter such that the average over
    tau=1,...,path_days of |lambda|max(tau) for S^0, pooled over
    ``n_calib_paths`` independent paths, equals ``target`` (paper Sec. 4
    calibration, target = 7.57), via ``scipy.optimize.brentq``.

    ``simulate_fn(param, rng) -> dict[int, np.ndarray]`` returns one path's
    P(t,tau) for tau=1,...,path_days.
    """

    def objective(param: float) -> float:
        rng = np.random.default_rng(seed)
        per_path = [
            diffusion_from_orbit(omega0_sorted, simulate_fn(param, rng), distribution_lags=())
            for _ in range(n_calib_paths)
        ]
        merged = merge_diffusion_results(per_path)
        avg = np.mean([np.mean(merged["S0"].lambda_max_by_tau[tau]) for tau in range(1, path_days + 1)])
        return avg - target

    return float(brentq(objective, *param_bounds, xtol=xtol, maxiter=maxiter))


def run_model(simulate_fn, param: float, n_paths: int, path_days: int, omega0_sorted: np.ndarray,
              distribution_lags: tuple[int, ...], seed: int) -> dict[str, DiffusionResults]:
    """Simulate ``n_paths`` independent paths with the calibrated parameter
    and pool their diffusion patterns (paper Sec. 4)."""
    rng = np.random.default_rng(seed)
    per_path = [
        diffusion_from_orbit(omega0_sorted, simulate_fn(param, rng), distribution_lags)
        for _ in range(n_paths)
    ]
    return merge_diffusion_results(per_path)


# ---------------------------------------------------------------------------
# Model 1: Wishart process (paper App. D.1)
# ---------------------------------------------------------------------------
def simulate_wishart_path(
    sigma: float, omega0_sorted: np.ndarray, l_dof: int, path_days: int, rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """P(t,tau) = Omega_0^(1/2) [I + sigma^2 B^T(tau) B(tau)] / (1 + sigma^2
    tau L) Omega_0^(1/2), B(tau) an L x K matrix of independent Brownian
    motions (paper App. D.1)."""
    K = len(omega0_sorted)
    sqrt_omega0 = np.sqrt(omega0_sorted)
    increments = rng.normal(size=(path_days, l_dof, K))
    b = np.cumsum(increments, axis=0)  # B(tau), Var(B(tau)_ij) = tau
    p_by_tau = {}
    for tau in range(1, path_days + 1):
        b_tau = b[tau - 1]
        inner = np.eye(K) + sigma ** 2 * (b_tau.T @ b_tau)
        p_by_tau[tau] = (sqrt_omega0[:, None] * inner * sqrt_omega0[None, :]) / (1.0 + sigma ** 2 * tau * l_dof)
    return p_by_tau


# ---------------------------------------------------------------------------
# Model 2: Wright-Fisher mean-reverting diffusion on correlation matrices
# (paper App. D.2)
# ---------------------------------------------------------------------------
def _psd_sqrt(matrix: np.ndarray) -> np.ndarray:
    """Symmetric PSD square root; negative eigenvalues (round-off) are
    clipped to zero before the square root."""
    eigval, eigvec = np.linalg.eigh((matrix + matrix.T) / 2.0)
    eigval = np.clip(eigval, 0.0, None)
    return (eigvec * np.sqrt(eigval)) @ eigvec.T


def _project_to_correlation(matrix: np.ndarray) -> np.ndarray:
    """Clip negative eigenvalues to zero then rescale the diagonal back to
    one (paper App. D.2: "after each Euler step, set negative eigenvalues to
    zero and bring the diagonal back to 1"; the corrected-Euler-scheme
    reference is Ahdida and Alfonsi 2013, Eqs. 39-40, not reproduced in
    detail by the paper -- see results/RESULTS.md)."""
    eigval, eigvec = np.linalg.eigh((matrix + matrix.T) / 2.0)
    eigval = np.clip(eigval, 0.0, None)
    a = (eigvec * eigval) @ eigvec.T
    d = np.sqrt(np.clip(np.diag(a), 1e-12, None))
    return a / np.outer(d, d)


def simulate_wright_fisher_path(
    u_per_day: float, omega0_sorted: np.ndarray, k_param: float, a_param: float,
    path_days: int, steps_per_day: int, rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """Euler-Maruyama simulation of
    dA = [kappa(c-A) + (c-A)kappa] du + sum_n a_n [sqrt(A - A e_n A) dW_n e_n^T
         + e_n dW_n^T sqrt(A - A e_n A)]
    with kappa = k_param*I, a_n = a_param, c = I, A(0) = I (paper App. D.2).
    ``u_per_day`` is the calibrated process time that elapses in one day;
    each day is advanced in ``steps_per_day`` Euler steps of size
    dt = u_per_day / steps_per_day, followed by the correlation-matrix
    projection of :func:`_project_to_correlation`.
    """
    K = len(omega0_sorted)
    sqrt_omega0 = np.sqrt(omega0_sorted)
    dt = u_per_day / steps_per_day
    sqrt_dt = np.sqrt(dt)
    identity = np.eye(K)
    a = identity.copy()
    p_by_tau = {}
    for day in range(1, path_days + 1):
        for _ in range(steps_per_day):
            drift = 2.0 * k_param * (identity - a) * dt
            diffusion = np.zeros((K, K))
            for n in range(K):
                m = a - np.outer(a[:, n], a[:, n])
                sqrt_m = _psd_sqrt(m)
                w_n = rng.normal(size=K) * sqrt_dt
                col = a_param * (sqrt_m @ w_n)
                diffusion[:, n] += col
                diffusion[n, :] += col
            a = _project_to_correlation(a + drift + diffusion)
        p_by_tau[day] = sqrt_omega0[:, None] * a * sqrt_omega0[None, :]
    return p_by_tau


# ---------------------------------------------------------------------------
# Model 3: Gram-Schmidt walk (paper App. D.3)
# ---------------------------------------------------------------------------
def simulate_gram_schmidt_path(
    eps: float, omega0_sorted: np.ndarray, mu: float, path_days: int, rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """O(tau+1) = GS[O(tau) + mu I + eps W], W a K x K matrix of independent
    standard normals, GS = row-wise Gram-Schmidt orthonormalisation without
    row/column permutation (paper App. D.3). P(t,tau) = O^T(t,tau) Omega_0
    O(t,tau)."""
    K = len(omega0_sorted)
    o = np.eye(K)
    p_by_tau = {}
    for tau in range(1, path_days + 1):
        w = rng.normal(size=(K, K))
        o = gram_schmidt_rows(o + mu * np.eye(K) + eps * w)
        p_by_tau[tau] = o.T @ np.diag(omega0_sorted) @ o
    return p_by_tau


# ---------------------------------------------------------------------------
# Model 4: Kac walk with drift (paper App. D.3)
# ---------------------------------------------------------------------------
def _rotate_rows(o: np.ndarray, i: int, j: int, angle: float) -> None:
    """Rotate rows i and j of ``o`` in place by ``angle`` (planar rotation
    preserving orthogonality of the rows)."""
    row_i, row_j = o[i].copy(), o[j].copy()
    c, s = np.cos(angle), np.sin(angle)
    o[i] = c * row_i + s * row_j
    o[j] = -s * row_i + c * row_j


def simulate_kac_walk_path(
    theta: float, omega0_sorted: np.ndarray, g_fraction: float, n_rotations: int, n_reversions: int,
    path_days: int, rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """Each day: ``n_rotations`` random rotations of two randomly chosen rows
    by angle +/-theta (random sign), followed by ``n_reversions`` reversion
    steps (paper App. D.3). A reversion step selects the row ``i`` with the
    largest |O_ii - 1|, the column ``j`` with the largest |O_ij - O_ji|, and
    rotates rows i, j by the fraction ``g_fraction`` of the angle that
    maximises O_ii + O_jj, i.e. atan2(O_ji - O_ij, O_ii + O_jj)."""
    K = len(omega0_sorted)
    o = np.eye(K)
    p_by_tau = {}
    for day in range(1, path_days + 1):
        for _ in range(n_rotations):
            i, j = rng.choice(K, size=2, replace=False)
            sign = rng.choice([-1.0, 1.0])
            _rotate_rows(o, int(i), int(j), sign * theta)
        for _ in range(n_reversions):
            i = int(np.argmax(np.abs(np.diag(o) - 1.0)))
            off = np.abs(o[i, :] - o[:, i])
            off[i] = -np.inf
            j = int(np.argmax(off))
            angle_star = np.arctan2(o[j, i] - o[i, j], o[i, i] + o[j, j])
            _rotate_rows(o, i, j, g_fraction * angle_star)
        p_by_tau[day] = o.T @ np.diag(omega0_sorted) @ o
    return p_by_tau


# ---------------------------------------------------------------------------
# Model 5: SDE on rotations (paper App. D.3)
# ---------------------------------------------------------------------------
def simulate_sde_rotations_path(
    eps: float, omega0_sorted: np.ndarray, mu: float, path_days: int, steps_per_day: int,
    rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """dO = mu(O^T - O) dt + eps dA, A an antisymmetric matrix of independent
    Brownian motions, Euler scheme with re-orthonormalisation (via polar
    decomposition) after every step (paper App. D.3). P(t,tau) = O^T(t,tau)
    Omega_0 O(t,tau)."""
    K = len(omega0_sorted)
    dt = 1.0 / steps_per_day
    sqrt_dt = np.sqrt(dt)
    o = np.eye(K)
    p_by_tau = {}
    for day in range(1, path_days + 1):
        for _ in range(steps_per_day):
            upper = np.triu(rng.normal(size=(K, K)) * sqrt_dt, k=1)
            d_a = upper - upper.T
            o = o + mu * (o.T - o) * dt + eps * d_a
            # Re-orthonormalise by polar decomposition: O <- U V^T, O = U S V^T (SVD).
            u, _, vt = np.linalg.svd(o)
            o = u @ vt
        p_by_tau[day] = o.T @ np.diag(omega0_sorted) @ o
    return p_by_tau
