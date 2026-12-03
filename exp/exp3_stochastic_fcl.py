"""Experiment 3 - Stochastic-FCL model simulation, calibration, and
comparison with empirical data (paper Sec. 3, App. C).

Simulates the model in which the reduced correlation matrix diffuses only
through the Factor Correlation Levels of the (non-orthogonal) risk factors:
    C_p^sim(t) = D(t)^{1/2} C_p0 D(t)^{1/2},
    D(t) = diag(exp(x_1(t)),...,exp(x_K(t))),
with each x_i an independent Ornstein-Uhlenbeck process of relaxation time
1/alpha = 60 days. The single free parameter sigma is calibrated so that the
average over tau=1,...,50 days of |lambda|max(tau) for the raw increment S^0
equals the empirical value (paper's calibration target, 7.57), then every
diffusion pattern is recomputed on the simulated series and compared with
the empirical measurements of Experiment 1.

Run: python -m exp.exp3_stochastic_fcl [--full]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.comparison import ks_distance, relative_rms_error
from src.config import (
    CALIBRATION_TARGET_LAMBDA_MAX,
    DISTRIBUTION_LAGS,
    MAX_LAG_DAYS,
    OU_ALPHA,
    RANDOM_SEED,
    SAMPLE_END_PAPER,
    SAMPLE_END_RUN,
    SAMPLE_START,
    SAMPLE_START_RUN,
    SIM_DAYS_PAPER,
    SIM_DAYS_RUN,
    STOCHASTIC_FCL_SIGMA_EXPECTED,
    UNIVERSE_SIZE_PAPER,
    UNIVERSE_SIZE_RUN,
)
from src.diffusion import average_lambda_max, compute_diffusion_patterns, mean_n_eff
from src.ou_model import calibrate_sigma, simulate_stochastic_fcl_cp
from src.pipeline import build_cp_series, unconditional_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

EXPECTED_LAMBDA_MAX_AT_50 = {"S0": 10.7, "S1": 8.35, "S2": 1.39}  # model's own expected values (paper Sec. 3)
EXPECTED_N_EFF = {"S0": 8.3, "S1": 9.0, "S2": 13.5}
EXPECTED_KS = {
    "S0": {1: 0.136, 10: 0.032, 30: 0.036},
    "S1": {1: 0.110, 10: 0.029, 30: 0.032},
    "S2": {1: 0.149, 10: 0.071, 30: 0.053},
}


def _empirical_data(n_stocks: int, start_date: str, end_date: str) -> tuple[np.ndarray, dict, int]:
    """Reuse the empirical C_p0 and diffusion patterns cached by
    ``exp.exp1_empirical_diffusion`` (outside the repository, under /tmp) when
    available, so the expensive five-minute-bar pipeline is not rebuilt for
    every experiment; otherwise recompute it from the shared pipeline."""
    if os.path.exists("/tmp/exp1_c_p0.npy") and os.path.exists("/tmp/exp1_patterns.pkl"):
        logger.info("reusing empirical C_p0 and diffusion patterns cached by exp1")
        c_p0 = np.load("/tmp/exp1_c_p0.npy")
        with open("/tmp/exp1_patterns.pkl", "rb") as fh:
            patterns = pickle.load(fh)
        with open("results/exp1_run_metadata.json") as fh:
            n_days = json.load(fh)["n_days"]
        return c_p0, patterns, n_days
    empirical = build_cp_series(n_stocks, start_date, end_date)
    c_p0 = unconditional_matrix(empirical["c_p_by_day"])
    patterns = compute_diffusion_patterns(empirical["c_p_by_day"], MAX_LAG_DAYS, DISTRIBUTION_LAGS)
    return c_p0, patterns, len(empirical["c_p_by_day"])


def run(n_stocks: int, start_date: str, end_date: str, sim_days: int) -> dict:
    c_p0, empirical_patterns, n_empirical_days = _empirical_data(n_stocks, start_date, end_date)
    empirical_curves = {k: average_lambda_max(empirical_patterns[k], MAX_LAG_DAYS) for k in ("S0", "S1", "S2")}
    empirical_target = empirical_curves["S0"].mean()
    logger.info("empirical average |lambda|max(S0) over tau=1..%d = %.3f (paper: %.2f)",
                MAX_LAG_DAYS, empirical_target, CALIBRATION_TARGET_LAMBDA_MAX)

    sigma = calibrate_sigma(
        c_p0, OU_ALPHA, n_days=sim_days, max_lag_days=MAX_LAG_DAYS,
        target_lambda_max=empirical_target, seed=RANDOM_SEED,
    )
    logger.info("calibrated sigma = %.4f (paper's reported value: %.4f)", sigma, STOCHASTIC_FCL_SIGMA_EXPECTED)

    c_p_sim_list = simulate_stochastic_fcl_cp(c_p0, OU_ALPHA, sigma, sim_days, seed=RANDOM_SEED)
    c_p_sim_by_day = {t: c for t, c in enumerate(c_p_sim_list)}
    sim_patterns = compute_diffusion_patterns(c_p_sim_by_day, MAX_LAG_DAYS, DISTRIBUTION_LAGS)
    sim_curves = {k: average_lambda_max(sim_patterns[k], MAX_LAG_DAYS) for k in ("S0", "S1", "S2")}
    sim_neff = {k: mean_n_eff(sim_patterns[k], MAX_LAG_DAYS) for k in ("S0", "S1", "S2")}

    rows = []
    for kind in ("S0", "S1", "S2"):
        rel_err = relative_rms_error(sim_curves[kind], empirical_curves[kind])
        row = {
            "increment_type": kind,
            "sim_lambda_max_at_tau50": sim_curves[kind][-1],
            "empirical_lambda_max_at_tau50": empirical_curves[kind][-1],
            "expected_lambda_max_at_tau50": EXPECTED_LAMBDA_MAX_AT_50[kind],
            "relative_rms_error_vs_empirical": rel_err,
            "sim_mean_n_eff": sim_neff[kind].mean(),
            "expected_n_eff": EXPECTED_N_EFF[kind],
        }
        for lag in DISTRIBUTION_LAGS:
            sim_eig = np.array(sim_patterns[kind].eigenvalues_by_tau[lag])
            emp_eig = np.array(empirical_patterns[kind].eigenvalues_by_tau[lag])
            row[f"ks_distance_tau{lag}"] = ks_distance(sim_eig, emp_eig)
            row[f"ks_distance_rescaled_tau{lag}"] = ks_distance(sim_eig, emp_eig, rescale_unit_variance=True)
            row[f"expected_ks_tau{lag}"] = EXPECTED_KS[kind][lag]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["calibrated_sigma"] = sigma
    summary["expected_sigma"] = STOCHASTIC_FCL_SIGMA_EXPECTED
    summary.to_csv("results/exp3_stochastic_fcl_summary.csv", index=False)
    logger.info("exp3 summary:\n%s", summary.to_string())

    tau = np.arange(1, MAX_LAG_DAYS + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind, color in zip(("S0", "S1", "S2"), ("tab:blue", "tab:orange", "tab:green")):
        ax.plot(tau, empirical_curves[kind], color=color, linestyle="-", label=f"empirical {kind}")
        ax.plot(tau, sim_curves[kind], color=color, linestyle="--", label=f"stochastic-FCL {kind}")
    ax.set_xlabel("time lag tau (days)")
    ax.set_ylabel("|lambda|max(tau)")
    ax.set_title("Stochastic-FCL model vs. empirical |lambda|max(tau) (paper Sec. 3)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/exp3_lambda_max_comparison.png", dpi=150)
    plt.close(fig)

    logger.info("exp3 done: %d empirical days, %d simulated days", n_empirical_days, sim_days)
    return {"n_empirical_days": n_empirical_days, "n_simulated_days": sim_days, "calibrated_sigma": sigma}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run the paper's full universe/sample/simulation configuration")
    args = parser.parse_args()
    if args.full:
        meta = run(UNIVERSE_SIZE_PAPER, SAMPLE_START, SAMPLE_END_PAPER, SIM_DAYS_PAPER)
    else:
        meta = run(UNIVERSE_SIZE_RUN, SAMPLE_START_RUN, SAMPLE_END_RUN, SIM_DAYS_RUN)
    with open("results/exp3_run_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
