"""Unit tests for src/factors.py: factor-portfolio weight construction
(paper Sec. 2.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FACTOR_NAMES
from src.factors import build_factor_weights, neutralize_and_scale


def test_neutralize_and_scale_is_market_neutral_and_unit_gross():
    exposure = pd.DataFrame(
        {"A": [1.0, 2.0, -3.0], "B": [2.0, -1.0, 0.0], "C": [-3.0, -1.0, 3.0]}
    )
    weights = neutralize_and_scale(exposure)
    # Each date's weights sum to zero (dollar-neutral, paper Sec. 2.1).
    np.testing.assert_allclose(weights.sum(axis=1).to_numpy(), 0.0, atol=1e-10)
    # Each date's gross exposure sums to one (unit L1 norm), except an
    # all-equal row whose demeaned exposure is identically zero.
    gross = weights.abs().sum(axis=1)
    nonzero_rows = exposure.sub(exposure.mean(axis=1), axis=0).abs().sum(axis=1) > 0
    np.testing.assert_allclose(gross[nonzero_rows].to_numpy(), 1.0, atol=1e-10)


def test_neutralize_and_scale_handles_zero_cross_sectional_dispersion():
    # All tickers identical on a given date: demeaned exposure is all zero,
    # must not raise or propagate NaN/inf.
    exposure = pd.DataFrame({"A": [1.0, 1.0], "B": [1.0, 1.0]})
    weights = neutralize_and_scale(exposure)
    assert np.all(np.isfinite(weights.to_numpy()))
    np.testing.assert_allclose(weights.to_numpy(), 0.0)


@pytest.fixture
def synthetic_universe():
    rng = np.random.default_rng(0)
    tickers = [f"T{i}" for i in range(8)]
    dates = pd.date_range("2020-01-01", periods=250, freq="B")
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(len(dates), len(tickers))), axis=0)),
        index=dates, columns=tickers,
    )
    dollar_volume = pd.DataFrame(
        rng.uniform(1e6, 1e7, size=(len(dates), len(tickers))), index=dates, columns=tickers
    )
    shares_outstanding = pd.Series(rng.uniform(1e7, 1e8, size=len(tickers)), index=tickers)
    sectors = ["energy", "finance", "it", "utilities", "consumer_staples",
               "industry", "pharmacy", "consumer_discretionary"]
    sector = pd.Series(sectors, index=tickers)
    dividend_yield = pd.Series(rng.uniform(0.0, 0.03, size=len(tickers)), index=tickers)
    fx_returns = pd.Series(rng.normal(0, 0.005, size=len(dates)), index=dates)
    rate_returns = pd.Series(rng.normal(0, 0.005, size=len(dates)), index=dates)
    return prices, dollar_volume, shares_outstanding, sector, dividend_yield, fx_returns, rate_returns


def test_build_factor_weights_produces_all_23_factors(synthetic_universe):
    prices, dollar_volume, shares_outstanding, sector, dividend_yield, fx_returns, rate_returns = synthetic_universe
    weights = build_factor_weights(
        prices, dollar_volume, shares_outstanding, sector, dividend_yield, fx_returns, rate_returns,
    )
    factors_present = sorted(set(weights.columns.get_level_values(0)))
    assert factors_present == sorted(FACTOR_NAMES)
    assert len(FACTOR_NAMES) == 23


def test_build_factor_weights_style_factors_are_market_neutral(synthetic_universe):
    prices, dollar_volume, shares_outstanding, sector, dividend_yield, fx_returns, rate_returns = synthetic_universe
    weights = build_factor_weights(
        prices, dollar_volume, shares_outstanding, sector, dividend_yield, fx_returns, rate_returns,
    )
    # After warm-up, every factor portfolio is dollar-neutral on every date
    # (paper Sec. 2.1: market-neutral risk factors).
    warmed_up = weights.iloc[-20:]
    for factor in FACTOR_NAMES:
        row_sums = warmed_up[factor].sum(axis=1)
        np.testing.assert_allclose(row_sums.to_numpy(), 0.0, atol=1e-8)


def test_build_factor_weights_sector_discretionary_vs_staples_sign(synthetic_universe):
    prices, dollar_volume, shares_outstanding, sector, dividend_yield, fx_returns, rate_returns = synthetic_universe
    weights = build_factor_weights(
        prices, dollar_volume, shares_outstanding, sector, dividend_yield, fx_returns, rate_returns,
    )
    row = weights["sector_discretionary_vs_staples"].iloc[-1]
    discretionary_tickers = sector[sector == "consumer_discretionary"].index
    staples_tickers = sector[sector == "consumer_staples"].index
    assert (row[discretionary_tickers] > 0).all()
    assert (row[staples_tickers] < 0).all()
