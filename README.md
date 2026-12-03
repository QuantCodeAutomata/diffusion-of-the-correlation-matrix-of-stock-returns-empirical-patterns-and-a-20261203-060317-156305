# Diffusion of the Correlation Matrix of Stock Returns

Replication of: Valeyre, S. (2024), *"Diffusion of the correlation matrix of
stock returns: empirical patterns and a model driven by the volatility of
risk factors"*.

This repository is a work in progress; see `results/RESULTS.md` for the
current status of each experiment once the first full run has completed.

## Layout

- `src/` — shared library: configuration, five-minute-return EMA estimation
  of the daily conditional covariance/overlap matrices, factor-portfolio
  construction, the reduced correlation matrix diffusion measures, the
  Ornstein-Uhlenbeck FCL model, and the five alternative models.
- `exp/` — experiment drivers, run as `python -m exp.<name>`.
- `data/` — `data_loader.py` loads five-minute OHLCV bars through the QuantX
  Dataloader REST API and reference/classification data through Massive REST.
- `tests/` — unit tests (`python -m pytest -m "not market_data"`) and
  market-data integration tests (`python -m pytest -m market_data`, require
  `DATALOADER_API_KEY` and `MASSIVE_API_KEY`).
- `results/` — aggregate metrics and static figures produced by the
  experiments, plus `RESULTS.md`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

## Running

```bash
python -m pytest -m "not market_data"
python -m exp.exp1_empirical_diffusion
python -m exp.exp2_fcl_ou
python -m exp.exp3_stochastic_fcl
python -m exp.exp4_alternative_models
```

Each experiment script accepts `--full` to run the paper's full configuration
(see `src/config.py` and `results/RESULTS.md` for the executed vs. paper
configuration of each experiment).
