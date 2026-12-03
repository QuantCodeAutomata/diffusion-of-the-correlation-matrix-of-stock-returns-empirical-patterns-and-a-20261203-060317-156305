"""Unit tests for src/comparison.py: the paper's model-vs-empirical
comparison protocol (paper Sec. 4, Table 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.comparison import ks_distance, mean_rank, relative_rms_error


def test_relative_rms_error_zero_for_identical_curves():
    measured = np.array([1.0, 2.0, 3.0, 4.0])
    assert relative_rms_error(measured, measured) == pytest.approx(0.0, abs=1e-12)


def test_relative_rms_error_known_value():
    measured = np.array([1.0, 1.0, 1.0, 1.0])
    simulated = np.array([2.0, 2.0, 2.0, 2.0])
    # RMS(|diff|) = 1, mean(measured) = 1 -> relative error = 1.
    assert relative_rms_error(simulated, measured) == pytest.approx(1.0, abs=1e-12)


def test_ks_distance_zero_for_identical_samples():
    rng = np.random.default_rng(0)
    sample = rng.normal(size=500)
    assert ks_distance(sample, sample) == pytest.approx(0.0, abs=1e-12)


def test_ks_distance_is_bounded_between_0_and_1():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, size=300)
    b = rng.normal(5, 2, size=300)
    d = ks_distance(a, b)
    assert 0.0 <= d <= 1.0
    # Clearly different distributions must have a large KS distance.
    assert d > 0.5


def test_ks_distance_rescale_unit_variance_reduces_scale_only_difference():
    rng = np.random.default_rng(2)
    base = rng.normal(size=1000)
    scaled = base * 5.0  # same shape, different scale
    d_raw = ks_distance(scaled, base, rescale_unit_variance=False)
    d_rescaled = ks_distance(scaled, base, rescale_unit_variance=True)
    assert d_rescaled < d_raw


def test_mean_rank_best_model_has_lowest_rank():
    criteria = pd.DataFrame(
        {"crit1": [0.1, 0.5, 0.9], "crit2": [0.2, 0.4, 0.8]},
        index=["best", "middle", "worst"],
    )
    ranks = mean_rank(criteria)
    assert ranks.index[0] == "best"
    assert ranks.index[-1] == "worst"
    assert ranks.is_monotonic_increasing
