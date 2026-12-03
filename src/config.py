"""Parameters for the replication of Valeyre (2024), "Diffusion of the
correlation matrix of stock returns: empirical patterns and a model driven
by the volatility of risk factors".

All experiment parameters live here as module-level UPPER_CASE variables.
No classes or dicts: each variable carries a comment with its meaning, unit
and source (paper section/equation, or "not specified in the paper").
"""

# ---------------------------------------------------------------------------
# Universe and sample period (paper Sec. 2.1: "500 most liquid US stocks,
# 2013 to 2018")
# ---------------------------------------------------------------------------
SAMPLE_START = "2013-01-02"          # paper's sample start (Sec. 2.1)
SAMPLE_END_PAPER = "2018-12-31"      # paper's sample end (Sec. 2.1), approximate (paper gives only the years)
UNIVERSE_SIZE_PAPER = 500            # number of stocks in the paper (Sec. 2.1)

# Executed (reduced) configuration: five-minute bars for 500 stocks over six
# years cannot be downloaded and processed within the replication's time
# budget (see results/RESULTS.md, "Deviations from the paper" for the
# measured download rate). The executed run keeps the full EMA/eigenvalue
# methodology and shortens only the universe size and the sample length.
UNIVERSE_SIZE_RUN = 40                # stocks actually downloaded and processed
SAMPLE_START_RUN = "2017-01-03"       # shortened sample start (run configuration)
SAMPLE_END_RUN = "2017-12-29"         # shortened sample end (run configuration)

# ---------------------------------------------------------------------------
# Risk factors (paper Sec. 2.1)
# ---------------------------------------------------------------------------
N_FACTORS = 23                        # K, number of market-neutral risk factors (paper Sec. 2.1), market mode excluded
FACTOR_NAMES = [
    "dividend_yield", "capitalisation", "volume_to_cap", "short_term_reversal",
    "momentum", "beta", "leverage", "sales_to_price", "book_to_price",
    "cash_to_price", "price_to_earnings", "earnings_growth", "fx_eur_usd",
    "rate_10y", "sector_energy", "sector_finance", "sector_it",
    "sector_utilities", "sector_consumer", "sector_industry", "sector_pharmacy",
    "sector_discretionary_vs_staples", "sector_real_estate",
]                                      # the 23 factors listed in paper Sec. 2.1

# ---------------------------------------------------------------------------
# EMA estimation of h(t) and gamma(t) from five-minute returns (paper App. B)
# ---------------------------------------------------------------------------
ALPHA_C_INV_DAYS = 5                  # 1/alpha_C in trading days (paper App. B, Eq. 12-16)
ALPHA_C = 1.0 / ALPHA_C_INV_DAYS      # EMA decay parameter alpha_C (per day)
BARS_PER_DAY = 72                     # average number of five-minute returns per trading day (paper App. B, Eq. 12)

# Calendar-day lookback fetched before SAMPLE_START(_RUN) so that every
# rolling-window factor exposure in src/factors.py (the longest being the
# cash_to_price/earnings_growth proxies, which span up to
# 2*momentum_window + momentum_window + shift ~= 185 trading days) and the
# EMA filter (alpha_C^-1 = 5 days) are fully converged before the first
# reported date; not specified in the paper (paper App. B, Eqs. 12-16).
WARMUP_CALENDAR_DAYS = 300

# ---------------------------------------------------------------------------
# Diffusion patterns (paper Sec. 2.2)
# ---------------------------------------------------------------------------
MAX_LAG_DAYS = 50                     # tau = 1,...,50 days (paper Sec. 2.2, Fig. 2)
DISTRIBUTION_LAGS = (1, 10, 30)       # lags at which rho_tau(lambda) is reported (paper Fig. 3)
CALIBRATION_TARGET_LAMBDA_MAX = 7.57  # average over tau=1..50 of |lambda|_max(tau) for S^0 (paper Sec. 2.2 / Sec. 3, calibration target)

# ---------------------------------------------------------------------------
# FCL dynamics and Ornstein-Uhlenbeck fit (paper Sec. 3, App. A)
# ---------------------------------------------------------------------------
VARIOGRAM_TAU0_DAYS = 5                # reference time scale tau_0 of the normalised variogram (paper App. A, = EMA period)
OU_RELAXATION_TIME_DAYS = 60           # 1/alpha, fixed relaxation time of the OU process (paper Sec. 3)
OU_ALPHA = 1.0 / OU_RELAXATION_TIME_DAYS

# ---------------------------------------------------------------------------
# Stochastic-FCL model simulation (paper Sec. 3, App. C)
# ---------------------------------------------------------------------------
SIM_DAYS_PAPER = 4000                  # length of the simulated FCL series in the paper (App. C)
SIM_DAYS_RUN = 4000                    # executed simulation length (simulation is cheap; no reduction needed)
STOCHASTIC_FCL_SIGMA_EXPECTED = 0.0877  # paper's calibrated sigma for the stochastic-FCL model (Table 1), reported for comparison only; sigma is re-calibrated in the run

# ---------------------------------------------------------------------------
# Alternative models (paper Sec. 4, App. D, Table 1)
# ---------------------------------------------------------------------------
ALT_MODELS_N_PATHS_PAPER = 2000        # number of independent paths per model (paper Sec. 4)
ALT_MODELS_N_PATHS_RUN = 2000          # executed number of paths (cheap to simulate at full size)
ALT_MODELS_PATH_DAYS = 50              # length of each path in days (= MAX_LAG_DAYS, paper Sec. 4)

# Monte Carlo sample size used only inside the sigma/theta/epsilon root-finding
# step (not a methodology parameter of the paper, which does not specify a
# calibration sample size): fewer paths per root-finder evaluation keep
# calibration of the slowest model (Wright-Fisher) within the replication's
# time budget while the brentq bisection still converges to a stable root.
ALT_MODELS_N_CALIB_PATHS = 100
ALT_MODELS_CALIB_MAXITER = 40

# Unconditional eigenvalues Omega_0 of C_p0 (K=23), used as the common starting
# point of every alternative model (paper Table 1 / Sec. 4, reported values)
OMEGA_0 = [
    22.66, 12.64, 8.77, 6.91, 5.36, 4.42, 3.63, 3.10, 2.64, 2.16, 1.81, 1.57,
    1.37, 1.21, 1.09, 0.99, 0.92, 0.86, 0.81, 0.75, 0.70, 0.65, 0.60,
]

# Wishart process (App. D.1): L (degrees-of-freedom parameter) is fixed, sigma
# is calibrated.
WISHART_L = 30                         # fixed degrees-of-freedom parameter (paper Table 1)
WISHART_SIGMA_EXPECTED = 0.0656         # paper's calibrated value (Table 1), for comparison only

# Wright-Fisher mean-reverting diffusion (App. D.2): (k, a) fixed, process
# time per day calibrated.
WRIGHT_FISHER_K = 8.51                  # fixed kappa parameter (paper Table 1), r = 2k/((K-2)a^2) = 1
WRIGHT_FISHER_A = 0.9                   # fixed a_n parameter (paper Table 1)
WRIGHT_FISHER_EULER_STEPS_PER_DAY = 4    # corrected Euler scheme steps per day (paper App. D.2)
WRIGHT_FISHER_U_PER_DAY_EXPECTED = 0.00119  # paper's calibrated process time per day (Table 1), for comparison only

# Gram-Schmidt walk (App. D.3)
GRAM_SCHMIDT_MU = 0.01                  # fixed drift towards identity (paper Table 1)
GRAM_SCHMIDT_EPS_EXPECTED = 0.0198       # paper's calibrated noise scale (Table 1), for comparison only

# Kac walk with drift (App. D.3)
KAC_N_ROTATIONS_PER_DAY = 15            # fixed number of random rotations per day (paper Table 1)
KAC_N_REVERSIONS_PER_DAY = 10           # fixed number of reversions per day (paper Table 1)
KAC_REVERSION_FRACTION = 0.2            # fixed fraction g of the optimal reversion angle (paper Table 1)
KAC_THETA_EXPECTED = 0.109              # paper's calibrated rotation angle (Table 1), for comparison only

# SDE on rotations (App. D.3)
SDE_ROTATIONS_MU = 0.02                 # fixed mean-reversion rate per day (paper Table 1)
SDE_ROTATIONS_STEPS_PER_DAY = 5         # Euler steps per day (paper App. D.3)
SDE_ROTATIONS_EPS_EXPECTED = 0.0257      # paper's calibrated noise scale (Table 1), for comparison only

# ---------------------------------------------------------------------------
# Random seeds (not specified in the paper: fixed here for reproducibility)
# ---------------------------------------------------------------------------
RANDOM_SEED = 20240101
