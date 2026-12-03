"""Experiment 2 - Factor Correlation Level dynamics and Ornstein-Uhlenbeck
process fitting (paper Sec. 3, App. A, Fig. 1).

For each of the K market-neutral risk factors, extracts the daily Factor
Correlation Level (FCL) from the conditional matrix h(t) estimated by the
shared pipeline, computes its normalised variogram, and compares it with the
theoretical variogram of an Ornstein-Uhlenbeck process with a fixed
relaxation time of 60 days.

Run: python -m exp.exp2_fcl_ou [--full]
"""

from __future__ import annotations

import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    OU_ALPHA,
    OU_RELAXATION_TIME_DAYS,
    SAMPLE_END_PAPER,
    SAMPLE_END_RUN,
    SAMPLE_START,
    SAMPLE_START_RUN,
    UNIVERSE_SIZE_PAPER,
    UNIVERSE_SIZE_RUN,
    VARIOGRAM_TAU0_DAYS,
)
from src.ou_model import extract_fcl, normalized_log_fcl, theoretical_ou_variogram, variogram
from src.pipeline import build_cp_series

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

MAX_VARIOGRAM_LAG_DAYS = 250  # long enough to see the rise above 1 (paper: 5-20 days) and the subsequent decrease


def run(n_stocks: int, start_date: str, end_date: str) -> dict:
    data = build_cp_series(n_stocks, start_date, end_date)
    factors = data["factors"]
    h = data["h"]

    fcl = extract_fcl(h, factors)
    log_fcl = normalized_log_fcl(fcl)

    max_lag = min(MAX_VARIOGRAM_LAG_DAYS, len(log_fcl) - VARIOGRAM_TAU0_DAYS - 1)
    tau = np.arange(1, max_lag + 1)
    variograms = {f: variogram(log_fcl[f].to_numpy(), max_lag, tau0=VARIOGRAM_TAU0_DAYS) for f in factors}
    theoretical = theoretical_ou_variogram(tau, alpha=OU_ALPHA, tau0=VARIOGRAM_TAU0_DAYS)

    var_df = pd.DataFrame({"tau_days": tau, **variograms, "theoretical_OU_60d": theoretical})
    var_df.to_csv("results/exp2_variogram_curves.csv", index=False)

    rows = []
    for f in factors:
        v = variograms[f]
        rows.append({
            "factor": f,
            "fcl_mean": fcl[f].mean(),
            "fcl_std": fcl[f].std(),
            "variogram_peak": v.max(),
            "variogram_peak_tau_days": int(tau[np.argmax(v)]),
            "variogram_rises_above_1_in_5_to_20d": bool(np.any(v[(tau >= 5) & (tau <= 20)] > 1.0)),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv("results/exp2_fcl_variogram_summary.csv", index=False)
    logger.info("exp2 summary:\n%s", summary.to_string())

    fig, ax = plt.subplots(figsize=(7, 5))
    for f in factors:
        ax.plot(tau, variograms[f], alpha=0.5, linewidth=1)
    ax.plot(tau, theoretical, color="black", linewidth=2, label=f"theoretical OU, 1/alpha={OU_RELAXATION_TIME_DAYS}d")
    ax.plot(tau, 2 * theoretical, color="black", linewidth=2, linestyle="--", label="theoretical OU x 2 (guide)")
    ax.axhline(1.0, color="grey", linestyle=":")
    ax.set_xlabel("time lag tau (days)")
    ax.set_ylabel("normalised variogram V(tau)")
    ax.set_title("FCL variograms vs. theoretical OU variogram (paper Fig. 1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/exp2_variogram.png", dpi=150)
    plt.close(fig)

    logger.info("exp2 done: %d trading days, %d factors, max_lag=%d", len(log_fcl), len(factors), max_lag)
    return {"n_days": len(log_fcl), "n_factors": len(factors), "max_lag_days": max_lag}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run the paper's full universe/sample configuration")
    args = parser.parse_args()
    if args.full:
        meta = run(UNIVERSE_SIZE_PAPER, SAMPLE_START, SAMPLE_END_PAPER)
    else:
        meta = run(UNIVERSE_SIZE_RUN, SAMPLE_START_RUN, SAMPLE_END_RUN)
    with open("results/exp2_run_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
