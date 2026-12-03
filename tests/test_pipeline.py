"""Unit tests for src/pipeline.py (the parts that do not require network
access; the full build_cp_series() is exercised by the market_data-marked
tests in test_diffusion.py/test_ou_model.py via the shared fixture)."""

from __future__ import annotations

import numpy as np

from src.pipeline import unconditional_matrix


def test_unconditional_matrix_is_the_mean_over_days():
    rng = np.random.default_rng(0)
    c_p_by_day = {f"day{i}": rng.normal(size=(5, 5)) for i in range(10)}
    result = unconditional_matrix(c_p_by_day)
    expected = np.mean(np.stack(list(c_p_by_day.values())), axis=0)
    np.testing.assert_allclose(result, expected)


def test_unconditional_matrix_single_day_returns_that_day():
    mat = np.eye(4) * 2.0
    result = unconditional_matrix({"only_day": mat})
    np.testing.assert_allclose(result, mat)
