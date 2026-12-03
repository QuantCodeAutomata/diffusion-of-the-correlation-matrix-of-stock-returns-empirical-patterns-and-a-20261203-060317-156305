# Repository guide for coding agents and contributors

This repository replicates Valeyre, S. (2024), *"Diffusion of the correlation
matrix of stock returns: empirical patterns and a model driven by the
volatility of risk factors"*: the reduction of the correlation matrix of US
stock returns to 23 market-neutral risk-factor portfolios, the measurement of
how this reduced matrix diffuses over time (largest eigenvalue of three types
of increment matrices S⁰, S¹, S², and their eigenvalue distributions), the
Ornstein-Uhlenbeck dynamics of the factor correlation levels, and a
comparison of the paper's stochastic-FCL model against five alternative
stochastic models of correlation-matrix dynamics (Wishart, Wright-Fisher,
Gram-Schmidt walk, Kac walk, SDE on rotations).

## Layout

- `src/` — flat library modules, no subdirectories:
  - `config.py` — every experiment parameter as a module-level constant, with
    a comment stating its meaning, unit and paper source (or "not specified
    in the paper"); paper-scale and executed-scale variables are kept side
    by side (e.g. `UNIVERSE_SIZE_PAPER` / `UNIVERSE_SIZE_RUN`).
  - `factors.py` — construction of the 23 market-neutral factor portfolios
    and their weights from loaded price/volume/reference data.
  - `ema_covariance.py` — the three-stage EMA filtering of five-minute
    return products into the daily conditional matrices h(t), γ(t) and the
    reduced correlation matrix C_p(t).
  - `diffusion.py` — the increment matrices S⁰, S¹, S², |λ|max(τ), the
    eigenvalue distributions ρ_τ(λ) and the effective number of directions
    N_eff.
  - `ou_model.py` — the FCL variogram, the Ornstein-Uhlenbeck fit, and the
    stochastic-FCL simulation and calibration.
  - `alt_models.py` — the five alternative models (Wishart, Wright-Fisher,
    Gram-Schmidt walk, Kac walk, SDE on rotations) and their calibration.
  - `comparison.py` — relative RMS error on |λ|max curves, Kolmogorov-Smirnov
    distances on eigenvalue distributions, and the mean-rank comparison.
  - `pipeline.py` — the shared empirical pipeline (load data, build factors,
    estimate h(t)/γ(t)/C_p(t)) called by Experiments 1–3.
- `exp/` — one driver script per experiment, run as `python -m exp.<name>`;
  each accepts `--full` to switch from the executed (reduced) configuration
  to the paper's configuration in `src/config.py`.
- `data/data_loader.py` — five-minute and daily OHLCV bars through the
  QuantX Dataloader REST API, and sector classification, shares outstanding
  and FX/rate proxy series through Massive REST; this is the only place that
  calls these APIs. No synthetic-data generator is used: all four
  experiments run on loaded market data or on model simulations defined by
  the paper's own equations, not on substituted data.
- `tests/` — `python -m pytest -m "not market_data"` runs unit tests on
  small synthetic fixtures (`tests/conftest.py`); `python -m pytest -m
  market_data` additionally runs integration tests against a small, cached
  slice of real data loaded through `data/data_loader.py` (skipped
  automatically when `DATALOADER_API_KEY` / `MASSIVE_API_KEY` are absent).
- `results/` — aggregate metrics (`.csv`), static figures (`.png`) and
  `RESULTS.md`, all written directly by the experiment scripts; no
  per-experiment subdirectories, no time series, no `.html` files.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY

python -m pytest -m "not market_data"   # unit tests, no network
python -m pytest -m market_data         # + integration tests on real data

python -m exp.exp1_empirical_diffusion   # add --full for the paper's 500-stock, 2013-2018 configuration
python -m exp.exp2_fcl_ou
python -m exp.exp3_stochastic_fcl
python -m exp.exp4_alternative_models
```

Running an experiment overwrites its output files in `results/`; the numbers
and verdicts written by hand into `results/RESULTS.md` must be re-checked
against the new files after a rerun and updated manually — they are not
regenerated automatically.

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  `UPPER_CASE` constants (no classes or parameter dicts); every constant has
  a comment naming its unit and paper source.
- Market data is loaded only through `data/data_loader.py`; no other module
  calls the QuantX Dataloader or Massive REST APIs directly.
- `DATALOADER_API_KEY` and `MASSIVE_API_KEY` are read from the environment
  (`.env`, never committed) and used only in requests to those two APIs.
- Deviations from the paper (reduced universe size and sample period,
  interpretations of underspecified details such as the factor-weight
  formula) are recorded only in `results/RESULTS.md`, not in code comments
  or config defaults.
- Raw or market-derived time series (prices, returns, equity curves,
  signals, factor realizations) and `.html` plots are never committed;
  `.gitignore` blocks the corresponding file extensions and the
  `data/cache/` directory used by the data loader.
