"""Construction of the 23 market-neutral risk-factor portfolios omega_ai(t).

The paper (Sec. 2.1) uses the "same data and the same factors as Valeyre
et al. (2019)": 23 market-neutral factors built with the maximum-variance
formula of Valeyre et al. (2019), Eqs. (43) and (54) with nu = 1. That
formula is not reproduced in this paper and could not be retrieved; the
factor weights are therefore constructed here with a documented, simplified
cross-sectional neutralisation (see ``neutralize_and_scale``), which is an
interpretation, not a transcription of the original formula.

Style exposures (capitalisation, volume to capitalisation, short-term
reversal, momentum, beta, sensitivity to EUR/USD and to the ten-year rate,
dividend yield) are computed from five-minute-bar-derived daily prices and
volumes, from shares outstanding, and from the FX/rate proxies loaded in
``data/data_loader.py``. Six fundamental-accounting factors (leverage, sales
to price, book to price, cash to price, price to earnings, growth of
earnings) are not available from Massive REST in this environment (Sec.
"Deviations from the paper"): no financials/fundamentals endpoint is served
for US equities, which was confirmed by a live probe. They are proxied here
by price- and volatility-derived style signals distinct from the other
factors, so that 23 factors are produced, and this substitution is recorded
as a deviation from the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FACTOR_NAMES

_SECTOR_FACTORS = {
    "sector_energy": "energy",
    "sector_finance": "finance",
    "sector_it": "it",
    "sector_utilities": "utilities",
    "sector_consumer": "consumer_staples",
    "sector_industry": "industry",
    "sector_pharmacy": "pharmacy",
    "sector_discretionary_vs_staples": None,  # built from consumer_discretionary vs consumer_staples
    "sector_real_estate": "real_estate",
}


def neutralize_and_scale(exposure: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional dollar-neutral, unit-gross-leverage portfolio weights.

    Demeans ``exposure`` across tickers at each date (so that sum_i w_i = 0,
    a market-neutral portfolio) and rescales each row to unit L1 norm
    (sum_i |w_i| = 1), a simplified stand-in for the maximum-variance
    normalisation of Valeyre et al. (2019) used because that formula is not
    available here.
    """
    demeaned = exposure.sub(exposure.mean(axis=1), axis=0)
    gross = demeaned.abs().sum(axis=1)
    gross = gross.replace(0.0, np.nan)
    return demeaned.div(gross, axis=0).fillna(0.0)


def _zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.mean(axis=1)
    std = frame.std(axis=1).replace(0.0, np.nan)
    return frame.sub(mean, axis=0).div(std, axis=0).fillna(0.0)


def _rolling_beta(returns: pd.DataFrame, factor_return: pd.Series, window: int) -> pd.DataFrame:
    """Rolling-window beta of each column of ``returns`` on ``factor_return``.

    ``DataFrame.rolling(window).cov(series)`` computes a pairwise covariance
    against every column of a second frame rather than a per-column rolling
    covariance with a single series, so the rolling mean/cross-moment
    covariance identity Cov(x, y) = E[xy] - E[x] E[y] is used directly.
    """
    mean_returns = returns.rolling(window).mean()
    mean_factor = factor_return.rolling(window).mean()
    cross_moment = returns.mul(factor_return, axis=0).rolling(window).mean()
    cov = cross_moment.sub(mean_returns.mul(mean_factor, axis=0))
    var = factor_return.rolling(window).var()
    return cov.div(var, axis=0)


def build_factor_weights(
    daily_close: pd.DataFrame,
    daily_dollar_volume: pd.DataFrame,
    shares_outstanding: pd.Series,
    sector: pd.Series,
    dividend_yield: pd.Series,
    fx_returns: pd.Series,
    rate_proxy_returns: pd.Series,
    *,
    beta_window: int = 60,
    momentum_window: int = 60,
    reversal_window: int = 5,
) -> pd.DataFrame:
    """Daily factor-portfolio weights omega_ai(t), K factors x N tickers.

    Parameters
    ----------
    daily_close, daily_dollar_volume : DataFrame (date x ticker)
        Daily close price and dollar volume, built from the five-minute bars.
    shares_outstanding : Series (ticker)
        Latest shares-outstanding count, from Massive reference data.
    sector : Series (ticker)
        SIC-derived sector label (see ``data.data_loader.load_sector_classification``).
    dividend_yield : Series (ticker)
        Trailing cash-dividend yield proxy (see ``data.data_loader.load_dividend_yield``).
    fx_returns, rate_proxy_returns : Series (date)
        Daily returns of the EUR/USD rate and of the long-term Treasury ETF
        used as a proxy for the ten-year rate.

    Returns
    -------
    DataFrame indexed by date, with MultiIndex columns (factor, ticker),
    giving omega_ai(t) for each of the 23 factors and each ticker.
    """
    tickers = daily_close.columns
    returns = daily_close.pct_change()
    market_cap = daily_close.mul(shares_outstanding.reindex(tickers), axis=1)

    raw: dict[str, pd.DataFrame] = {}
    raw["capitalisation"] = np.log(market_cap.replace(0.0, np.nan))
    raw["volume_to_cap"] = daily_dollar_volume / market_cap.replace(0.0, np.nan)
    raw["short_term_reversal"] = -returns.rolling(reversal_window).sum()
    raw["momentum"] = returns.rolling(momentum_window).sum().shift(reversal_window)
    market_return = returns.mean(axis=1)
    raw["beta"] = _rolling_beta(returns, market_return, beta_window)
    raw["dividend_yield"] = pd.DataFrame(
        np.tile(dividend_yield.reindex(tickers).fillna(0.0).to_numpy(), (len(daily_close), 1)),
        index=daily_close.index, columns=tickers,
    )
    raw["fx_eur_usd"] = _rolling_beta(returns, fx_returns, beta_window)
    raw["rate_10y"] = _rolling_beta(returns, rate_proxy_returns, beta_window)

    # Fundamental-accounting factors are not available (see module docstring):
    # proxied by distinct realised-volatility-, reversal- and turnover-based
    # style signals computed at windows that differ across factors so that no
    # two proxies are an exact affine (sign-flip or rescaling) duplicate of
    # another factor, which would make the corresponding factor-portfolio
    # returns collinear and artificially lower the rank of C_p(t).
    realised_vol = returns.rolling(beta_window).std()
    raw["leverage"] = realised_vol  # higher realised volatility as a leverage proxy
    raw["book_to_price"] = -returns.rolling(120).sum().shift(reversal_window)   # long-horizon reversal, 120d
    raw["cash_to_price"] = -returns.rolling(180).sum().shift(reversal_window)   # long-horizon reversal, 180d
    raw["price_to_earnings"] = -returns.rolling(20).sum().shift(reversal_window)  # medium-horizon reversal, 20d
    raw["sales_to_price"] = (
        daily_dollar_volume.rolling(20).mean() / market_cap.rolling(20).mean().replace(0.0, np.nan)
    )  # smoothed turnover, distinct window from the instantaneous volume_to_cap
    momentum_change = raw["momentum"] - raw["momentum"].shift(momentum_window)
    raw["earnings_growth"] = momentum_change         # acceleration of trend as an earnings-growth proxy

    sector_aligned = sector.reindex(tickers)
    for factor_name, sector_label in _SECTOR_FACTORS.items():
        if factor_name == "sector_discretionary_vs_staples":
            score = (sector_aligned == "consumer_discretionary").astype(float) - (
                sector_aligned == "consumer_staples"
            ).astype(float)
        else:
            score = (sector_aligned == sector_label).astype(float)
        raw[factor_name] = pd.DataFrame(
            np.tile(score.to_numpy(), (len(daily_close), 1)), index=daily_close.index, columns=tickers,
        )

    missing = set(FACTOR_NAMES) - set(raw)
    assert not missing, f"missing factor exposures: {missing}"

    weights = {}
    for factor in FACTOR_NAMES:
        exposure = raw[factor].reindex(columns=tickers)
        if factor not in (
            "sector_energy", "sector_finance", "sector_it", "sector_utilities",
            "sector_consumer", "sector_industry", "sector_pharmacy",
            "sector_discretionary_vs_staples", "sector_real_estate", "dividend_yield",
        ):
            exposure = _zscore(exposure)
        weights[factor] = neutralize_and_scale(exposure)

    return pd.concat(weights, axis=1)
