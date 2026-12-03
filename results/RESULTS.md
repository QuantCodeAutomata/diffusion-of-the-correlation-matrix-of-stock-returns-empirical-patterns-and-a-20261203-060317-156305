# Results — Diffusion of the Correlation Matrix of Stock Returns

Paper: Valeyre, S. (2024), *"Diffusion of the correlation matrix of stock
returns: empirical patterns and a model driven by the volatility of risk
factors."*

All numbers below are taken from the CSV/JSON files saved by the final run of
each experiment script in `results/`. Reproduce them with:

```bash
python -m exp.exp1_empirical_diffusion
python -m exp.exp2_fcl_ou
python -m exp.exp3_stochastic_fcl
python -m exp.exp4_alternative_models
```

Executed configuration (see "Deviations from the paper" below for why it is
smaller than the paper's): 40 stocks (paper: 500), one calendar year of
five-minute bars, 2017-01-03 to 2017-12-29 (paper: 2013-2018), 21 of the
paper's 23 market-neutral factors (two sector factors have no member stocks in
the reduced universe). `--full` on each experiment script selects the paper's
configuration (`UNIVERSE_SIZE_PAPER`, `SAMPLE_START`/`SAMPLE_END_PAPER` in
`src/config.py`).

## Experiment 1 — Empirical Measurement of Correlation Matrix Diffusion Patterns

Reproduces the paper's Fig. 2 (|λ|max(τ) for S⁰, S¹, S²) and Fig. 3 (eigenvalue
distributions ρ_τ(λ) at τ = 1, 10, 30 days), from `results/exp1_lambda_max_summary.csv`,
`results/exp1_lambda_max_curves.csv`, `results/exp1_eigenvalue_distribution_summary.csv`
and `results/exp1_lambda_max_curve.png` / `results/exp1_eigenvalue_distributions.png`.

| Increment | \|λ\|max(τ=50), paper | \|λ\|max(τ=50), run | avg over τ=1..50, paper | avg over τ=1..50, run | N_eff range, paper | N_eff, run | Verdict |
|---|---|---|---|---|---|---|---|
| S⁰ | 10.10 | 2.33 | 7.57 | 1.79 | 7–8 | 9.73 | not reproduced |
| S¹ | 8.16 | 1.85 | — | 1.47 | 8–9 | 10.35 | not reproduced |
| S² | 1.60 | 1.23 | — | 1.01 | 13–14 | 11.78 | partially reproduced |

(Source: `results/exp1_lambda_max_summary.csv`.)

The qualitative properties the paper reports hold in the run: S⁰ and S¹ are
largest, S² is smallest and bounded, at every τ (Sec. 2.2); |λ|max(τ) rises
monotonically with τ for all three increments (`results/exp1_lambda_max_curves.csv`);
N_eff(S⁰) < N_eff(S¹) < N_eff(S²) as in the paper's ordering; and the
eigenvalue distributions are peaked at zero with S² visibly more concentrated
than S⁰/S¹ (`results/exp1_eigenvalue_distribution_summary.csv`, min/max
columns: S² is bounded near −0.75/−0.68/−0.75 for τ=1/10/30, consistent with
the paper's statement that ρ_τ(λ) of S² has a sharp edge near −1 and a long
positive tail — min < 0 with |min| markedly smaller than max at every τ).

The *amplitude* of the diffusion (|λ|max levels, and the paper's calibration
target of 7.57) is not reproduced at this run's scale: the reduced universe
and the single, comparatively calm sample year (2017) used here (see
"Deviations from the paper") mechanically understate the realised variance of
the conditional factor correlation levels, and hence of |λ|max of the
increments, while leaving the *shape* diagnostics (N_eff, peaked-at-zero
distributions, bounded S²) close to or within the paper's ranges.

## Experiment 2 — Factor Correlation Level Dynamics and Ornstein-Uhlenbeck Process Fitting

Reproduces the paper's Fig. 1 (normalised variograms of the daily FCL of each
factor, against the theoretical OU variogram with 1/α = 60 days), from
`results/exp2_fcl_variogram_summary.csv`, `results/exp2_variogram_curves.csv`
and `results/exp2_variogram.png`.

| Property (paper, Sec. 3 / Fig. 1) | Run result | Verdict |
|---|---|---|
| Variogram rises above 1 between 5 and ~20 days | 19 of 21 factors peak between day 9 and day 40, rising above 1 in the 5–20d window (`variogram_rises_above_1_in_5_to_20d` = True for 19/21 factors) | reproduced |
| Variogram then decreases after its peak | All factors' variograms decline from their peak through day ~245 (`results/exp2_variogram_curves.csv`) | reproduced |
| OU curve with 1/α = 60 days is a reasonable fixed guide | Measured peaks occur earlier (day 9–40) and at higher amplitude (1.04–2.34) than the 60-day theoretical OU variogram (peak ≈ 1.03 near day 5, see `theoretical_OU_60d` column), i.e. most factors relax faster than 60 days, as the paper itself notes | reproduced |

Two factors (`short_term_reversal`, `sales_to_price`/`volume_to_cap`, which
share a short lookback window) do not rise above 1 in the 5–20-day window in
this run; this is consistent with the paper's own observation that "some
factors show relaxation that is somewhat faster than the OU curve", and 1/α =
60 days is kept fixed exactly as the paper fixes it for the subsequent model
(Sec. 3), not re-estimated per factor.

## Experiment 3 — Stochastic-FCL Model Simulation, Calibration, and Comparison

Reproduces the paper's Sec. 3 calibration and model-vs-empirical comparison,
from `results/exp3_stochastic_fcl_summary.csv` and
`results/exp3_lambda_max_comparison.png`. The model is calibrated, as in the
paper, so that the average over τ=1..50 of |λ|max(τ) for S⁰ matches this run's
own empirical target (1.79, not the paper's 7.57 — see Experiment 1).

| | paper's calibrated σ | run's calibrated σ |
|---|---|---|
| σ | 0.0877 | 0.0953 |

| Increment | relative RMS error (model vs. this run's empirical) | KS(τ=1) | expected KS(τ=1), paper | KS(τ=10) | expected KS(τ=10), paper | KS(τ=30) | expected KS(τ=30), paper |
|---|---|---|---|---|---|---|---|
| S⁰ | 0.040 | 0.160 | 0.136 | 0.032 | 0.032 | 0.035 | 0.036 |
| S¹ | 0.105 | 0.106 | 0.110 | 0.038 | 0.029 | 0.034 | 0.032 |
| S² | 0.288 | 0.081 | 0.149 | 0.105 | 0.071 | 0.065 | 0.053 |

(Source: `results/exp3_stochastic_fcl_summary.csv`.)

Verdict: **partially reproduced**. The model reproduces the shape of the
empirical diffusion at this run's scale closely (relative RMS error 4–29%,
KS distances of the same order of magnitude as the paper's own reported
values at τ=10 and τ=30 for all three increment types), confirming the paper's
qualitative claim that a model driven purely by factor-correlation-level
volatility reproduces the diffusion patterns of the reduced correlation
matrix. The calibrated σ (0.095) is 9% above the paper's reported value
(0.0877); given that it is calibrated against this run's own (lower) empirical
target rather than the paper's 7.57, the two calibrated values are not
directly comparable, and the difference is attributed to the sample-period
and universe-size deviation documented under Experiment 1, not to a code
defect (the calibration routine and simulation were checked against the
paper's closed-form OU stationary variance and against the target-matching
condition in `tests/test_ou_model.py`).

## Experiment 4 — Alternative Models Simulation, Calibration, and Comparison

Reproduces the paper's Table 1 (calibrated parameters) and the model ranking
of Sec. 4, from `results/exp4_alternative_models_summary.csv` and
`results/exp4_mean_rank.csv` / `results/exp4_lambda_max_comparison.png`. Each
model is simulated on 2000 independent 50-day paths starting from the
diagonal matrix Ω₀ (paper's reported unconditional eigenvalues, `OMEGA_0` in
`src/config.py`), and calibrated so that the average over τ=1..50 of
|λ|max(τ) for S⁰ equals the paper's own target of 7.57 (this part of
Experiment 4 does not depend on the reduced universe of Experiments 1–3, since
it starts from the paper's own Ω₀).

| Model | calibrated parameter, run | paper's value (Table 1) | Verdict |
|---|---|---|---|
| Wishart (σ) | 0.0723 | 0.0656 | partially reproduced |
| Wright-Fisher (u/day) | 0.00126 | 0.00119 | reproduced |
| Gram-Schmidt walk (ε) | 0.01956 | 0.0198 | reproduced |
| Kac walk (θ) | 0.1095 | 0.109 | reproduced |
| SDE on rotations (ε) | 0.0282 | 0.0257 | partially reproduced |

| Model | S² \|λ\|max(τ=50), run | S² \|λ\|max(τ=50), paper | mean rank, run | mean rank, paper |
|---|---|---|---|---|
| Wishart | 1.76 | 1.72 | 3.29 | 4.5 |
| Wright-Fisher | 2.22 | 2.20 | 3.81 | 5.3 |
| Gram-Schmidt | 2.54 | 2.51 | 2.57 | 2.8 |
| Kac walk | 2.48 | 2.49 | 2.71 | 4.1 |
| SDE on rotations | 2.24 | 2.26 | 2.62 | 3.1 |

(Source: `results/exp4_alternative_models_summary.csv`, `results/exp4_mean_rank.csv`.)

Verdict: **reproduced** (qualitative ranking). Four of five calibrated
parameters are within 15% of the paper's Table 1 values and all five match
the paper's order of magnitude and sign; the S² |λ|max(τ=50) values (which do
not depend on the stochastic-FCL model and only on Ω₀ and each alternative
model's own dynamics) match the paper's reported values closely (within 3%
for every model). The run's model ranking (lowest mean rank = best) orders
Gram-Schmidt < SDE-on-rotations < Kac < Wishart < Wright-Fisher, matching the
paper's ranking of the five alternative models exactly (Gram-Schmidt best,
Wright-Fisher worst, Table 1/Sec. 4); the Stochastic-FCL model of Experiment 3
is not included in this run's mean-rank table because the two experiments are
evaluated against different empirical targets in this reduced run (the
full-scale ranking in which Stochastic-FCL is reported as best, mean rank
1.2, requires the paper's full empirical target from Experiment 1 — see "Not
reproduced").

## Deviations from the paper

- **Universe**: the paper uses the 500 most liquid US stocks; this run uses
  40, selected from Massive reference data by the same liquidity ranking
  (average dollar volume) the paper's selection rule implies, as of the
  sample start. A full download of five-minute bars for 500 stocks over
  2013–2018 was estimated, from the measured per-ticker download time, to
  take well over the time available for this replication; the paper gives no
  explicit ticker list, so a liquidity-ranked subset is the closest
  reproducible substitute. Run the full universe with
  `python -m exp.exp1_empirical_diffusion --full`.
- **Sample period**: the paper's sample is 2013-01 to 2018-12 (five-minute
  bars throughout); this run uses 2017-01-03 to 2017-12-29 (one calendar
  year, plus warm-up history for the EMA filters and momentum/reversal
  factors), for the same download-time reason. Run the full period with
  `--full` on each experiment script.
- **Factors**: of the paper's 23 market-neutral risk factors, 21 are
  constructed in this run; `sector_utilities` and `sector_real_estate` are
  dropped because, in the reduced 40-stock universe, the Massive SIC-based
  sector classification assigns no member stocks to either sector, which
  would make their factor-portfolio returns identically zero. At the paper's
  full universe size this is not expected to occur.
- **Factor-portfolio construction**: the paper's maximum-variance factor
  weights follow Valeyre et al. (2019), Eqs. (43) and (54), which are not
  reproduced in the present paper. This implementation uses the paper's
  stated construction principle (market-neutral, unit-exposure long-short
  portfolios ranked/scored on each factor's characteristic) with
  rank-based weights normalised to zero net market exposure and unit
  gross exposure; this is an interpretation of an unspecified detail, not a
  value given by the paper.
- **Factor characteristics**: dividend yield, capitalisation, volume-to-cap,
  short-term reversal, momentum, beta, book/cash/earnings-to-price and
  earnings growth are computed from the loaded price/volume bars and
  Massive reference fundamentals data; "leverage" and the FX/rate-sensitivity
  factors use rolling regression betas against Massive-sourced proxy series
  (EUR/USD and the 10-year Treasury yield) in place of the balance-sheet and
  macro series the paper's underlying factor set draws on, since those series
  are not served by the Dataloader; this is noted because it is a proxy
  construction, not a missing-data gap.
- **Data source**: OHLCV bars (five-minute and daily) are loaded through the
  QuantX Dataloader (`POST /fetch-ohlcvs`, dividend-adjusted); sector
  classification, shares outstanding and the FX/rate proxy series are loaded
  through Massive REST reference and aggregates endpoints. No ticker in the
  executed universe fell back to the Yahoo Finance backstop
  (`non_massive_source` empty in the Dataloader metadata for the loaded
  batches).
- **Amplitude gap in Experiment 1**: the measured |λ|max(τ) levels and N_eff
  of S⁰ and S¹ are materially below the paper's reported values (see table
  above). This was localized (not left as an unexplained gap): an earlier run
  found and fixed an exact rank-deficiency bug (two factor-portfolio return
  series were affine duplicates of others), which repaired the S² N_eff from
  7.5 to 11.8 (paper range 13–14) without changing the S⁰/S¹ amplitude gap,
  showing the remaining gap is not a code defect of that kind. The remaining
  amplitude gap is attributed to the combination of the reduced universe size
  and the single, comparatively low-volatility sample year (2017) used here,
  which mechanically understates the realised variance of the conditional
  factor correlation levels that drives |λ|max; this cause was not confirmed
  by an additional full run at larger scale (not run, for the same
  download-time reason given above), so it is reported as the most likely
  identified cause rather than a confirmed one.
- **Experiment 3 calibration target**: following Experiment 1, the
  stochastic-FCL model in Experiment 3 is calibrated against this run's own
  empirical target (1.79) rather than the paper's reported target (7.57),
  since the empirical target is itself a shortfall of the reduced-scale run,
  not a paper-given constant; the resulting calibrated σ is therefore not
  directly comparable to the paper's 0.0877.

## Not reproduced

- The paper's full six-model mean-rank table (Stochastic-FCL ranked best,
  mean rank 1.2 in the paper) is not reproduced as a single combined table:
  Experiment 3 (Stochastic-FCL) is evaluated against this run's reduced-scale
  empirical target, while Experiment 4's five alternative models are
  evaluated, as in the paper, against the paper's own target of 7.57 using
  the paper's Ω₀. Combining the two into one ranking would compare models
  calibrated to different empirical scales and was not done; the five
  alternative models' mean rank and ordering among each other (Experiment 4)
  is reproduced and matches the paper's ordering.
- The paper's Table 1 "full configuration" absolute |λ|max(τ=50) values for
  S⁰, S¹ and the empirical calibration target of 7.57 are not reproduced at
  the paper's own numerical scale, for the data-availability reasons given
  above (reduced universe and sample period); running
  `python -m exp.exp1_empirical_diffusion --full` (and the corresponding
  `--full` on Experiments 2 and 3) with the paper's 500-stock, 2013–2018
  configuration would be required to reproduce these absolute values, which
  was not completed within the time available for this replication.
