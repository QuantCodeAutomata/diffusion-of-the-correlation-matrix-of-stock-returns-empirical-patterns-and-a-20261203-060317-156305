"""Shared empirical pipeline: from five-minute bars to the daily reduced
correlation matrix C_p(t) (paper Sec. 2.1, Eq. 1 and App. B).

This module is the single place where the universe is selected, market data
is loaded, the 23 factor-portfolio weights are built, and the three-stage EMA
filter is applied. Experiments 1 and 2 both call :func:`build_cp_series` so
that they share one data-loading path and one implementation of each common
component, as required by the replication's shared-pipeline convention.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from data.data_loader import (
    load_dividend_yield,
    load_macro_proxies,
    load_ohlcv,
    load_shares_outstanding,
    load_sector_classification,
    select_liquid_universe,
)
from src.config import FACTOR_NAMES, WARMUP_CALENDAR_DAYS
from src.ema_covariance import daily_reduced_matrices, estimate_h_gamma, weights_to_daily_arrays
from src.factors import build_factor_weights

logger = logging.getLogger(__name__)


def load_five_minute_returns(tickers: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    """Five-minute log-returns r_i(t) per ticker (paper Sec. 2.1, below Eq. 1),
    pivoted to one column per ticker, regular-session bars only."""
    bars, meta = load_ohlcv(tickers, start_date, end_date, timeframe="5m")
    logger.info(
        "loaded %d five-minute bars for %d tickers (%s to %s); non-massive sources: %s",
        len(bars), bars["ticker"].nunique(), start_date, end_date, meta["non_massive_source"],
    )
    close = bars.pivot(index="timestamp", columns="ticker", values="close").sort_index()
    returns = np.log(close).diff()
    return returns.dropna(how="all")


def daily_close_and_dollar_volume(tickers: list[str], start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily close price and dollar volume, built by resampling the same
    five-minute bars used for the EMA estimation (one data source, Sec.
    2.1)."""
    bars, _ = load_ohlcv(tickers, start_date, end_date, timeframe="5m")
    daily = bars.groupby(["ticker", "date"]).agg(close=("close", "last"), dollar_volume=("close", "mean"))
    daily["dollar_volume"] = bars.groupby(["ticker", "date"]).apply(
        lambda g: float((g["close"] * g["volume"]).sum()), include_groups=False
    )
    close = daily["close"].unstack("ticker").sort_index()
    dollar_volume = daily["dollar_volume"].unstack("ticker").sort_index()
    return close, dollar_volume


def build_cp_series(
    n_stocks: int,
    start_date: str,
    end_date: str,
    identity_date: str | None = None,
) -> dict:
    """Build the daily reduced correlation matrix C_p(t) over [start_date,
    end_date] for the ``n_stocks`` most liquid US common stocks (paper Sec.
    2.1).

    Returns a dict with keys:
    ``tickers`` (list[str]), ``factors`` (list[str], length K=23),
    ``c_p_by_day`` (dict date -> (K,K) ndarray), ``h``/``gamma`` (DataFrames
    from :func:`estimate_h_gamma`).
    """
    identity_date = identity_date or end_date
    tickers = select_liquid_universe(identity_date, n_stocks)
    logger.info("selected %d liquid tickers as of %s: %s", len(tickers), identity_date, tickers)

    # Fetch a calendar-day lookback before start_date so that the longest
    # rolling-window factor exposure and the EMA filter are fully warmed up
    # before the first reported date (see config.WARMUP_CALENDAR_DAYS); the
    # extra days are dropped from the returned series below.
    fetch_start = (pd.Timestamp(start_date) - pd.Timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")

    returns_5min = load_five_minute_returns(tickers, fetch_start, end_date)
    loaded_tickers = [t for t in tickers if t in returns_5min.columns]
    returns_5min = returns_5min[loaded_tickers]

    daily_close, daily_dollar_volume = daily_close_and_dollar_volume(loaded_tickers, fetch_start, end_date)
    shares_outstanding = load_shares_outstanding(loaded_tickers)
    sector = load_sector_classification(loaded_tickers)
    last_close = daily_close.ffill().iloc[-1]
    dividend_yield = load_dividend_yield(loaded_tickers, end_date, close_price=last_close)
    macro = load_macro_proxies(fetch_start, end_date)
    macro = macro.reindex(daily_close.index).fillna(0.0)

    weights = build_factor_weights(
        daily_close, daily_dollar_volume, shares_outstanding, sector, dividend_yield,
        macro["fx_eur_usd"], macro["rate_10y"],
    )

    # A sector factor can have zero cross-sectional membership in a reduced
    # universe (e.g. no real-estate or utilities names among the most liquid
    # stocks), unlike in the paper's 500-stock universe. Such a factor
    # portfolio then carries zero weight on every day, so its conditional
    # variance is identically zero and the gamma-normalisation of Eq. 16 is
    # ill-defined (0/0). These factors are dropped here; this universe-
    # coverage limitation is recorded in results/RESULTS.md.
    dropped_factors = [f for f in FACTOR_NAMES if np.allclose(weights[f].to_numpy(), 0.0)]
    active_factors = [f for f in FACTOR_NAMES if f not in dropped_factors]
    if dropped_factors:
        logger.warning(
            "dropping %d factor(s) with zero cross-sectional membership in this "
            "universe: %s", len(dropped_factors), dropped_factors,
        )
    weights = weights[active_factors]
    weights_by_day = weights_to_daily_arrays(weights, active_factors, loaded_tickers)

    h, gamma = estimate_h_gamma(returns_5min, weights_by_day, active_factors)
    K = len(active_factors)

    # Drop the warm-up period: keep only trading days within [start_date, end_date].
    keep = (h.index >= pd.Timestamp(start_date)) & (h.index <= pd.Timestamp(end_date))
    h, gamma = h.loc[keep], gamma.loc[keep]

    c_p_by_day = daily_reduced_matrices(h, gamma, K)
    logger.info(
        "estimated C_p(t) for %d trading days over %d factors, %d stocks (warm-up: %s to %s, reported: %s to %s)",
        len(c_p_by_day), K, len(loaded_tickers), fetch_start, start_date, start_date, end_date,
    )

    return {
        "tickers": loaded_tickers,
        "factors": active_factors,
        "dropped_factors": dropped_factors,
        "c_p_by_day": c_p_by_day,
        "h": h,
        "gamma": gamma,
    }


def unconditional_matrix(c_p_by_day: dict) -> np.ndarray:
    """C_p0 = average over the sample of the daily measured C_p(t) matrices
    (paper Sec. 3, used as the common starting point of the stochastic-FCL
    model and of every alternative model)."""
    stacked = np.stack(list(c_p_by_day.values()))
    return stacked.mean(axis=0)
