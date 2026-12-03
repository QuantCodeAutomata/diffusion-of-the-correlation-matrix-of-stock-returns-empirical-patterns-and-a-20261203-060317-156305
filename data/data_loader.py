"""Market data for the correlation-matrix-diffusion replication.

Five-minute OHLCV bars come from the QuantX Dataloader REST API. Reference
data used to build the sector factors (SIC classification) and the
dividend-yield factor (cash dividends) come from Massive REST, since the
Dataloader does not serve them. FX and government-bond proxies used for the
macro-sensitivity factors are five-minute (or daily) bars loaded through the
same Dataloader endpoint with market-prefixed symbols.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15
MAX_PARALLEL = 4
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path("/tmp/corr_diffusion_cache")  # outside the repository, never committed


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _keys() -> tuple[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return dataloader_key, massive_key


def _dataloader_headers() -> dict[str, str]:
    dataloader_key, massive_key = _keys()
    return {"Authorization": f"Bearer {dataloader_key}", "X-Massive-Api-Key": massive_key}


def _massive_headers() -> dict[str, str]:
    _, massive_key = _keys()
    return {"Authorization": f"Bearer {massive_key}"}


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _dataloader_headers()
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(method, API_ROOT + route, json=body, headers=headers, timeout=900)
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"], "ticker": f"batch{batch}", "dataset_name": "ohlcv",
        "timeframe": request["timeframe"], "start_date": request["start_date"],
        "end_date": request["end_date"], "file_format": "csv", "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict], timeframe: str) -> pd.DataFrame:
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))
    bars = pd.concat(frames, ignore_index=True)
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    bars.insert(2, "time_et", local.dt.time)
    bars = bars.sort_values(["ticker", "timestamp"], ignore_index=True)
    if timeframe in ("1d", "1wk", "1mo"):
        # Daily+ bars are stamped at New York midnight: no intraday session to filter.
        return bars
    # Regular session only (09:30-16:00 New York time): excludes pre/post
    # market bars, which are thin and would distort the five-minute returns.
    session_start, session_end = pd.Timestamp("09:30").time(), pd.Timestamp("16:00").time()
    in_session = (bars["time_et"] >= session_start) & (bars["time_et"] <= session_end)
    return bars.loc[in_session].reset_index(drop=True)


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict]]:
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details, request["timeframe"]) if loaded else pd.DataFrame()
    return bars, details


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "5m",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    yahoo_backstop: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Bars for ``tickers`` over the inclusive window, regular-session rows only.

    Returns rows of timestamp (UTC), date and time_et (New York trading time),
    ticker, open, high, low, close, volume, sorted by ticker and time, plus
    metadata with every ticker's ``ticker_details`` entry.
    """
    request = {
        "timeframe": timeframe, "start_date": start_date, "end_date": end_date,
        "source": "massive", "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(
            lambda item: _load_batch({**request, "tickers": item[1]}, item[0]),
            enumerate(batches),
        ))
    frames = [bars for bars, _ in results if not bars.empty]
    details = [detail for _, batch_details in results for detail in batch_details]
    failed = {d["ticker"]: d.get("error") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
    meta = {
        "request": request, "ticker_details": details, "failed": failed,
        "non_massive_source": {
            d["ticker"]: d["data_source"] for d in details
            if d.get("data_source") not in (None, "massive")
        },
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


def _massive_get(route: str, params: dict) -> dict:
    for attempt in range(3):
        response = requests.get(MASSIVE_ROOT + route, params=params, headers=_massive_headers(), timeout=60)
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(2 ** attempt)
    response.raise_for_status()
    return response.json()


def load_sector_classification(tickers: list[str]) -> pd.Series:
    """SIC-code-derived sector label per ticker, from Massive reference data.

    Used as a proxy for the nine sector/industry factors of the paper (energy,
    finance, information technology, utilities, consumer, industry, pharmacy,
    consumer discretionary vs staples, real estate), since the paper does not
    publish its own sector taxonomy.
    """
    # Standard SIC-division ranges (U.S. SEC SIC code list) mapped to the nine
    # sector/industry factors of the paper. Oil & gas extraction (1200-1399)
    # and petroleum refining (2900-2912) are both "energy"; semiconductors
    # and computer equipment/services (3570-3579, 3600-3699, 7370-7379) are
    # "it"; SIC major group 60-67 (6000-6799) is "finance" (incl. insurers);
    # a ticker outside every listed range (e.g. telecom carriers, SIC 48xx,
    # which is not one of the paper's nine sectors) is left as "other".
    sic_to_sector = {
        "energy": list(range(1200, 1400)) + list(range(2900, 2913)) + list(range(4610, 4620)),
        "utilities": range(4900, 5000),
        "finance": range(6000, 6800),
        "pharmacy": range(2830, 2837),
        "it": list(range(3570, 3580)) + list(range(3600, 3700)) + list(range(7370, 7380)),
        "real_estate": range(6500, 6600),
        "industry": list(range(1000, 1200)) + list(range(2800, 2830)) + list(range(2840, 2900))
        + list(range(3000, 3570)) + list(range(3700, 4000)),
        "consumer_discretionary": list(range(2300, 2400)) + list(range(5200, 5620))
        + list(range(5700, 6000)) + list(range(7800, 8000)),
        "consumer_staples": list(range(2000, 2100)) + list(range(2100, 2200))
        + list(range(5400, 5500)) + [5912],
    }

    def classify(sic: int) -> str:
        for sector, codes in sic_to_sector.items():
            if sic in codes:
                return sector
        return "other"

    labels = {}
    for ticker in tickers:
        try:
            detail = _massive_get(f"/v3/reference/tickers/{ticker}", {})["results"]
            sic = int(detail.get("sic_code") or -1)
        except (requests.HTTPError, ValueError, KeyError):
            sic = -1
        labels[ticker] = classify(sic)
    return pd.Series(labels, name="sector")


def _common_stock_tickers(max_pages: int = 10) -> set[str]:
    """All active US common-stock tickers (type CS) known to Massive reference
    data, used to filter out ETFs, warrants and share classes from the
    liquidity ranking."""
    tickers: set[str] = set()
    url, params = MASSIVE_ROOT + "/v3/reference/tickers", {
        "market": "stocks", "type": "CS", "active": "true", "limit": 1000,
    }
    for page in range(max_pages):
        response = requests.get(url, params=params if page == 0 else None, headers=_massive_headers(), timeout=30)
        response.raise_for_status()
        payload = response.json()
        tickers.update(x["ticker"] for x in payload.get("results", []))
        url = payload.get("next_url")
        if not url:
            break
    return tickers


def select_liquid_universe(as_of_date: str, n_stocks: int) -> list[str]:
    """Top ``n_stocks`` US common stocks by dollar volume on ``as_of_date``.

    Implements the paper's "most liquid US stocks" selection rule (Sec. 2.1)
    from Massive's grouped-daily aggregates (dollar volume = volume-weighted
    average price * volume), restricted to active common-stock tickers (type
    CS), which excludes ETFs, warrants and share classes.
    """
    data = _massive_get(f"/v2/aggs/grouped/locale/us/market/stocks/{as_of_date}", {"adjusted": "true"})
    rows = data.get("results", [])
    if not rows:
        raise DataloaderError(f"No grouped-daily data for {as_of_date}")
    frame = pd.DataFrame(rows)
    frame["dollar_volume"] = frame["v"] * frame["vw"]
    common_stocks = _common_stock_tickers()
    frame = frame[frame["T"].isin(common_stocks)]
    # Dual-class tickers with a "." share-class suffix (e.g. "BRK.B") are not
    # resolved by the Dataloader fetch-ohlcvs route in this environment
    # (confirmed by a live probe: "no open column in the answer"); excluded
    # here and recorded in results/RESULTS.md as a data-availability deviation.
    frame = frame[~frame["T"].str.contains(".", regex=False)]
    frame = frame.sort_values("dollar_volume", ascending=False)
    return frame["T"].head(n_stocks).tolist()


def load_shares_outstanding(tickers: list[str]) -> pd.Series:
    """Latest weighted-shares-outstanding count per ticker, from Massive
    reference data, used to build market capitalisation for the
    ``capitalisation`` and ``volume_to_cap`` factors."""
    shares = {}
    for ticker in tickers:
        try:
            detail = _massive_get(f"/v3/reference/tickers/{ticker}", {})["results"]
            shares[ticker] = float(detail.get("weighted_shares_outstanding") or detail.get("share_class_shares_outstanding") or 0.0)
        except (requests.HTTPError, ValueError, KeyError, TypeError):
            shares[ticker] = 0.0
    return pd.Series(shares, name="shares_outstanding")


def load_macro_proxies(start_date: str, end_date: str) -> pd.DataFrame:
    """Daily EUR/USD and ten-year-rate proxy returns via the Dataloader.

    EUR/USD uses the market-prefixed symbol ``C:EURUSD``; the ten-year
    Treasury rate is proxied by the inverse daily return of ``IEF`` (the
    iShares 7-10 Year Treasury Bond ETF), since Massive/Dataloader serve bond
    prices, not Treasury yields directly.
    """
    bars, _ = load_ohlcv(["C:EURUSD", "IEF"], start_date, end_date, timeframe="1d", use_cache=True)
    wide = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    returns = wide.pct_change(fill_method=None)
    return pd.DataFrame({
        "fx_eur_usd": returns["C:EURUSD"],
        "rate_10y": -returns["IEF"],  # bond price falls when yields rise
    })


def load_dividend_yield(
    tickers: list[str], as_of: str, lookback_days: int = 365, close_price: pd.Series | None = None
) -> pd.Series:
    """Trailing cash-dividend yield per ticker as of ``as_of``: trailing cash
    dividends from Massive reference data, divided by ``close_price`` (the
    ticker's close price as of ``as_of``) to obtain a dimensionless yield
    comparable across tickers, as required by the ``dividend_yield`` factor
    (paper Sec. 2.1). If ``close_price`` is not given, the raw trailing cash
    amount is returned instead (not a yield)."""
    end = pd.Timestamp(as_of)
    start = end - pd.Timedelta(days=lookback_days)
    cash_dividends = {}
    for ticker in tickers:
        try:
            data = _massive_get("/v3/reference/dividends", {
                "ticker": ticker, "limit": 20, "order": "desc", "sort": "ex_dividend_date",
                "ex_dividend_date.lte": end.strftime("%Y-%m-%d"),
                "ex_dividend_date.gte": start.strftime("%Y-%m-%d"),
            })
            cash = sum(
                r["cash_amount"] for r in data.get("results", [])
                if start <= pd.Timestamp(r["ex_dividend_date"]) <= end
            )
        except requests.HTTPError:
            cash = 0.0
        cash_dividends[ticker] = cash
    cash_series = pd.Series(cash_dividends, name="trailing_cash_dividends")
    if close_price is None:
        return cash_series
    price = close_price.reindex(cash_series.index)
    yield_series = (cash_series / price.replace(0.0, pd.NA)).fillna(0.0)
    yield_series.name = "dividend_yield"
    return yield_series
