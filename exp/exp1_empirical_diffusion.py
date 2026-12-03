"""Experiment 1 - Empirical measurement of correlation matrix diffusion
patterns (paper Sec. 2, Figs. 2-3).

Builds the daily reduced correlation matrix C_p(t) of the risk-factor
portfolios from five-minute stock returns, then measures:
  (1) |lambda|max(tau), the largest eigenvalue in absolute value of the S^0,
      S^1, S^2 increment matrices, averaged over t, as a function of the
      time lag tau = 1,...,50 days (paper Fig. 2);
  (2) the distribution rho_tau(lambda) of all eigenvalues of these increment
      matrices at tau = 1, 10, 30 days (paper Fig. 3);
  (3) the effective number of directions N_eff(t, tau) carrying the
      increments (paper Eq. 6).

Run: python -m exp.exp1_empirical_diffusion [--full]
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CALIBRATION_TARGET_LAMBDA_MAX,
    DISTRIBUTION_LAGS,
    MAX_LAG_DAYS,
    SAMPLE_END_PAPER,
    SAMPLE_END_RUN,
    SAMPLE_START,
    SAMPLE_START_RUN,
    UNIVERSE_SIZE_PAPER,
    UNIVERSE_SIZE_RUN,
)
from src.diffusion import average_lambda_max, compute_diffusion_patterns, mean_n_eff
from src.pipeline import build_cp_series, unconditional_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

# Paper's reported expected outcomes (Sec. 2.2 / results section), used only
# for the comparison table, never to alter the computation.
EXPECTED_LAMBDA_MAX_AT_50 = {"S0": 10.1, "S1": 8.16, "S2": 1.60}
EXPECTED_AVG_S0 = 7.57
EXPECTED_N_EFF_RANGE = {"S0": (7.0, 8.0), "S1": (8.0, 9.0), "S2": (13.0, 14.0)}


def run(n_stocks: int, start_date: str, end_date: str) -> dict:
    data = build_cp_series(n_stocks, start_date, end_date)
    c_p0 = unconditional_matrix(data["c_p_by_day"])
    np.save("/tmp/exp1_c_p0.npy", c_p0)  # consumed by exp3/exp4; not a repo artifact
    with open("/tmp/exp1_factors.json", "w") as fh:
        json.dump(data["factors"], fh)

    patterns = compute_diffusion_patterns(data["c_p_by_day"], MAX_LAG_DAYS, DISTRIBUTION_LAGS)
    # Cached outside the repository for reuse by exp3/exp4 (model-vs-empirical
    # comparison), never committed: this is a pooled eigenvalue sample, not a
    # date-indexed series, but it is still kept out of version control.
    with open("/tmp/exp1_patterns.pkl", "wb") as fh:
        pickle.dump(patterns, fh)

    curves = {kind: average_lambda_max(patterns[kind], MAX_LAG_DAYS) for kind in ("S0", "S1", "S2")}
    neff_curves = {kind: mean_n_eff(patterns[kind], MAX_LAG_DAYS) for kind in ("S0", "S1", "S2")}

    tau = np.arange(1, MAX_LAG_DAYS + 1)
    curve_df = pd.DataFrame({"tau_days": tau, **{f"{k}_lambda_max": curves[k] for k in curves}})
    curve_df.to_csv("results/exp1_lambda_max_curves.csv", index=False)

    summary_rows = []
    for kind in ("S0", "S1", "S2"):
        summary_rows.append({
            "increment_type": kind,
            "lambda_max_at_tau50": curves[kind][-1],
            "expected_lambda_max_at_tau50": EXPECTED_LAMBDA_MAX_AT_50[kind],
            "avg_lambda_max_tau1_50": curves[kind].mean(),
            "mean_n_eff": neff_curves[kind].mean(),
            "expected_n_eff_low": EXPECTED_N_EFF_RANGE[kind][0],
            "expected_n_eff_high": EXPECTED_N_EFF_RANGE[kind][1],
        })
    summary = pd.DataFrame(summary_rows)
    summary["expected_avg_S0"] = EXPECTED_AVG_S0
    summary.to_csv("results/exp1_lambda_max_summary.csv", index=False)
    logger.info("exp1 summary:\n%s", summary.to_string())

    # Eigenvalue-distribution summary statistics (not the raw pooled sample,
    # which would be a bar-indexed series): mean, std, skew, and quantiles of
    # rho_tau(lambda) at tau = 1, 10, 30 days (paper Fig. 3).
    dist_rows = []
    for kind in ("S0", "S1", "S2"):
        for lag in DISTRIBUTION_LAGS:
            vals = np.array(patterns[kind].eigenvalues_by_tau[lag])
            dist_rows.append({
                "increment_type": kind, "tau_days": lag, "n_eigenvalues": len(vals),
                "mean": vals.mean(), "std": vals.std(), "min": vals.min(), "max": vals.max(),
                "q05": np.quantile(vals, 0.05), "q50": np.quantile(vals, 0.5), "q95": np.quantile(vals, 0.95),
            })
    pd.DataFrame(dist_rows).to_csv("results/exp1_eigenvalue_distribution_summary.csv", index=False)

    # Figures (static images only).
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind in ("S0", "S1", "S2"):
        ax.plot(tau, curves[kind], label=kind)
    ax.set_xlabel("time lag tau (days)")
    ax.set_ylabel("|lambda|max(tau)")
    ax.set_title("Largest eigenvalue of the increment matrices (paper Fig. 2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/exp1_lambda_max_curve.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(DISTRIBUTION_LAGS), 3, figsize=(12, 10))
    for row, lag in enumerate(DISTRIBUTION_LAGS):
        for col, kind in enumerate(("S0", "S1", "S2")):
            vals = patterns[kind].eigenvalues_by_tau[lag]
            axes[row, col].hist(vals, bins=60, density=True, color="steelblue")
            axes[row, col].set_title(f"{kind}, tau={lag}d")
            axes[row, col].set_xlabel("lambda")
    fig.suptitle("Eigenvalue distributions rho_tau(lambda) (paper Fig. 3)")
    fig.tight_layout()
    fig.savefig("results/exp1_eigenvalue_distributions.png", dpi=150)
    plt.close(fig)

    logger.info(
        "exp1 done: %d trading days, %d factors, tickers=%s", len(data["c_p_by_day"]),
        len(data["factors"]), len(data["tickers"]),
    )
    return {
        "n_days": len(data["c_p_by_day"]), "n_factors": len(data["factors"]),
        "n_tickers": len(data["tickers"]), "dropped_factors": data["dropped_factors"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run the paper's full universe/sample configuration")
    args = parser.parse_args()
    if args.full:
        meta = run(UNIVERSE_SIZE_PAPER, SAMPLE_START, SAMPLE_END_PAPER)
    else:
        meta = run(UNIVERSE_SIZE_RUN, SAMPLE_START_RUN, SAMPLE_END_RUN)
    with open("results/exp1_run_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
