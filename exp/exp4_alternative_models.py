"""Experiment 4 - Alternative models simulation, calibration, and comparison
with empirical data (paper Sec. 4, App. D, Table 1).

Simulates five standard models of stochastic covariance/correlation
matrices -- the Wishart process, the mean-reverting Wright-Fisher diffusion,
and three mean-reverting random walks on rotation matrices (Gram-Schmidt,
Kac walk with drift, SDE on rotations) -- each starting from the diagonal
matrix diag(Omega_0) built from the paper's reported unconditional
eigenvalues (Table 1). Each model's single free parameter is calibrated so
that the average over tau=1,...,50 days of |lambda|max(tau) for the raw
increment S^0 equals the empirical calibration target (7.57, Sec. 2.2/3).
All diffusion patterns are then compared with the empirical measurements of
Experiment 1 and ranked against each other and against the stochastic-FCL
model of Experiment 3 (paper Sec. 4, Table 1, "mean rank").

Run: python -m exp.exp4_alternative_models [--full]
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.alt_models import (
    calibrate_on_average_lambda_max,
    merge_diffusion_results,
    run_model,
    simulate_gram_schmidt_path,
    simulate_kac_walk_path,
    simulate_sde_rotations_path,
    simulate_wishart_path,
    simulate_wright_fisher_path,
)
from src.comparison import ks_distance, mean_rank, relative_rms_error
from src.config import (
    ALT_MODELS_CALIB_MAXITER,
    ALT_MODELS_N_CALIB_PATHS,
    ALT_MODELS_N_PATHS_PAPER,
    ALT_MODELS_N_PATHS_RUN,
    ALT_MODELS_PATH_DAYS,
    CALIBRATION_TARGET_LAMBDA_MAX,
    DISTRIBUTION_LAGS,
    GRAM_SCHMIDT_EPS_EXPECTED,
    GRAM_SCHMIDT_MU,
    KAC_N_REVERSIONS_PER_DAY,
    KAC_N_ROTATIONS_PER_DAY,
    KAC_REVERSION_FRACTION,
    KAC_THETA_EXPECTED,
    MAX_LAG_DAYS,
    OMEGA_0,
    RANDOM_SEED,
    SAMPLE_END_PAPER,
    SAMPLE_END_RUN,
    SAMPLE_START,
    SAMPLE_START_RUN,
    SDE_ROTATIONS_EPS_EXPECTED,
    SDE_ROTATIONS_MU,
    SDE_ROTATIONS_STEPS_PER_DAY,
    UNIVERSE_SIZE_PAPER,
    UNIVERSE_SIZE_RUN,
    WISHART_L,
    WISHART_SIGMA_EXPECTED,
    WRIGHT_FISHER_A,
    WRIGHT_FISHER_EULER_STEPS_PER_DAY,
    WRIGHT_FISHER_K,
    WRIGHT_FISHER_U_PER_DAY_EXPECTED,
)
from src.diffusion import average_lambda_max, compute_diffusion_patterns, mean_n_eff
from src.pipeline import build_cp_series, unconditional_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

# Paper Sec. 4 / Table 1, parameter calibration bounds (not stated by the
# paper; chosen wide enough to bracket the paper's reported calibrated
# values with scipy.optimize.brentq).
PARAM_BOUNDS = {
    "wishart": (1e-4, 0.5),
    "wright_fisher": (1e-5, 0.05),
    "gram_schmidt": (1e-4, 0.2),
    "kac": (1e-3, 1.0),
    "sde_rotations": (1e-4, 0.2),
}

EXPECTED_PARAM = {
    "wishart": WISHART_SIGMA_EXPECTED,
    "wright_fisher": WRIGHT_FISHER_U_PER_DAY_EXPECTED,
    "gram_schmidt": GRAM_SCHMIDT_EPS_EXPECTED,
    "kac": KAC_THETA_EXPECTED,
    "sde_rotations": SDE_ROTATIONS_EPS_EXPECTED,
}

# Paper's own expected |lambda|max(tau=50) and mean-rank outcomes (Sec. 4,
# Table 1 and surrounding text), used only for the comparison table.
EXPECTED_LAMBDA_MAX_S2_AT_50 = {
    "wishart": 1.72, "wright_fisher": 2.20, "gram_schmidt": 2.51,
    "kac": 2.49, "sde_rotations": 2.26,
}
EXPECTED_MEAN_RANK = {
    "stochastic_fcl": 1.2, "gram_schmidt": 2.8, "sde_rotations": 3.1,
    "kac": 4.1, "wishart": 4.5, "wright_fisher": 5.3,
}


def _simulate_fn_factory(name: str, path_days: int):
    """Bind every fixed parameter of a model so that only
    ``simulate_fn(param, rng)`` remains, as required by
    :func:`src.alt_models.calibrate_on_average_lambda_max` and
    :func:`src.alt_models.run_model` (paper App. D, Table 1 fixed
    parameters)."""
    omega0_sorted = np.array(sorted(OMEGA_0))
    if name == "wishart":
        return functools.partial(
            lambda sigma, rng: simulate_wishart_path(sigma, omega0_sorted, WISHART_L, path_days, rng)
        )
    if name == "wright_fisher":
        return functools.partial(
            lambda u, rng: simulate_wright_fisher_path(
                u, omega0_sorted, WRIGHT_FISHER_K, WRIGHT_FISHER_A, path_days,
                WRIGHT_FISHER_EULER_STEPS_PER_DAY, rng,
            )
        )
    if name == "gram_schmidt":
        return functools.partial(
            lambda eps, rng: simulate_gram_schmidt_path(eps, omega0_sorted, GRAM_SCHMIDT_MU, path_days, rng)
        )
    if name == "kac":
        return functools.partial(
            lambda theta, rng: simulate_kac_walk_path(
                theta, omega0_sorted, KAC_REVERSION_FRACTION, KAC_N_ROTATIONS_PER_DAY,
                KAC_N_REVERSIONS_PER_DAY, path_days, rng,
            )
        )
    if name == "sde_rotations":
        return functools.partial(
            lambda eps, rng: simulate_sde_rotations_path(
                eps, omega0_sorted, SDE_ROTATIONS_MU, path_days, SDE_ROTATIONS_STEPS_PER_DAY, rng,
            )
        )
    raise ValueError(f"unknown model {name}")


def _empirical_data(n_stocks: int, start_date: str, end_date: str) -> dict:
    """Reuse the empirical diffusion patterns cached by
    ``exp.exp1_empirical_diffusion`` when available (paper Sec. 2.2),
    otherwise recompute them from the shared pipeline."""
    if os.path.exists("/tmp/exp1_patterns.pkl"):
        logger.info("reusing empirical diffusion patterns cached by exp1")
        with open("/tmp/exp1_patterns.pkl", "rb") as fh:
            return pickle.load(fh)
    empirical = build_cp_series(n_stocks, start_date, end_date)
    return compute_diffusion_patterns(empirical["c_p_by_day"], MAX_LAG_DAYS, DISTRIBUTION_LAGS)


def run(n_stocks: int, start_date: str, end_date: str, n_paths: int) -> dict:
    omega0_sorted = np.array(sorted(OMEGA_0))
    empirical_patterns = _empirical_data(n_stocks, start_date, end_date)
    empirical_curves = {k: average_lambda_max(empirical_patterns[k], MAX_LAG_DAYS) for k in ("S0", "S1", "S2")}

    models = ("wishart", "wright_fisher", "gram_schmidt", "kac", "sde_rotations")
    calibrated_params: dict[str, float] = {}
    sim_results: dict[str, dict] = {}

    for name in models:
        simulate_fn = _simulate_fn_factory(name, ALT_MODELS_PATH_DAYS)
        logger.info("calibrating %s ...", name)
        param = calibrate_on_average_lambda_max(
            simulate_fn, PARAM_BOUNDS[name], ALT_MODELS_N_CALIB_PATHS, ALT_MODELS_PATH_DAYS,
            omega0_sorted, CALIBRATION_TARGET_LAMBDA_MAX, seed=RANDOM_SEED,
            maxiter=ALT_MODELS_CALIB_MAXITER,
        )
        calibrated_params[name] = param
        logger.info("%s calibrated parameter = %.5f (paper: %.5f)", name, param, EXPECTED_PARAM[name])
        sim_results[name] = run_model(
            simulate_fn, param, n_paths, ALT_MODELS_PATH_DAYS, omega0_sorted, DISTRIBUTION_LAGS,
            seed=RANDOM_SEED + 1,
        )

    rows = []
    criteria_rows = {}
    for name in models:
        res = sim_results[name]
        sim_curves = {k: average_lambda_max(res[k], MAX_LAG_DAYS) for k in ("S0", "S1", "S2")}
        row = {"model": name, "calibrated_param": calibrated_params[name], "expected_param": EXPECTED_PARAM[name]}
        criteria = {}
        for kind in ("S0", "S1", "S2"):
            rel_err = relative_rms_error(sim_curves[kind], empirical_curves[kind])
            row[f"{kind}_lambda_max_at_tau50"] = sim_curves[kind][-1]
            row[f"{kind}_relative_rms_error"] = rel_err
            criteria[f"rel_err_{kind}"] = rel_err
            for lag in DISTRIBUTION_LAGS:
                sim_eig = np.array(res[kind].eigenvalues_by_tau[lag])
                emp_eig = np.array(empirical_patterns[kind].eigenvalues_by_tau[lag])
                ks = ks_distance(sim_eig, emp_eig)
                ks_rescaled = ks_distance(sim_eig, emp_eig, rescale_unit_variance=True)
                row[f"{kind}_ks_tau{lag}"] = ks
                row[f"{kind}_ks_rescaled_tau{lag}"] = ks_rescaled
                criteria[f"ks_{kind}_tau{lag}"] = ks
                criteria[f"ks_rescaled_{kind}_tau{lag}"] = ks_rescaled
        row["S2_lambda_max_at_tau50_expected"] = EXPECTED_LAMBDA_MAX_S2_AT_50[name]
        rows.append(row)
        criteria_rows[name] = criteria

    summary = pd.DataFrame(rows)
    summary.to_csv("results/exp4_alternative_models_summary.csv", index=False)
    logger.info("exp4 summary:\n%s", summary.to_string())

    criteria_df = pd.DataFrame(criteria_rows).T  # rows = models, columns = criteria (paper Sec. 4, Table 1)
    ranks = mean_rank(criteria_df)
    rank_df = ranks.reset_index()
    rank_df.columns = ["model", "mean_rank"]
    rank_df["expected_mean_rank"] = rank_df["model"].map(EXPECTED_MEAN_RANK)
    rank_df.to_csv("results/exp4_mean_rank.csv", index=False)
    logger.info("exp4 mean rank (lower is better):\n%s", rank_df.to_string())

    tau = np.arange(1, MAX_LAG_DAYS + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for ax, kind in zip(axes, ("S0", "S1", "S2")):
        ax.plot(tau, empirical_curves[kind], color="black", label="empirical")
        for name in models:
            sim_curves_k = average_lambda_max(sim_results[name][kind], MAX_LAG_DAYS)
            ax.plot(tau, sim_curves_k, label=name)
        ax.set_title(kind)
        ax.set_xlabel("time lag tau (days)")
    axes[0].set_ylabel("|lambda|max(tau)")
    axes[0].legend(fontsize=6)
    fig.suptitle("Alternative models vs. empirical |lambda|max(tau) (paper Sec. 4)")
    fig.tight_layout()
    fig.savefig("results/exp4_lambda_max_comparison.png", dpi=150)
    plt.close(fig)

    logger.info("exp4 done: %d models, %d paths per model, %d days per path", len(models), n_paths, ALT_MODELS_PATH_DAYS)
    return {"models": list(models), "n_paths": n_paths, "path_days": ALT_MODELS_PATH_DAYS, "calibrated_params": calibrated_params}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run the paper's full universe/sample/path-count configuration")
    args = parser.parse_args()
    if args.full:
        meta = run(UNIVERSE_SIZE_PAPER, SAMPLE_START, SAMPLE_END_PAPER, ALT_MODELS_N_PATHS_PAPER)
    else:
        meta = run(UNIVERSE_SIZE_RUN, SAMPLE_START_RUN, SAMPLE_END_RUN, ALT_MODELS_N_PATHS_RUN)
    with open("results/exp4_run_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
