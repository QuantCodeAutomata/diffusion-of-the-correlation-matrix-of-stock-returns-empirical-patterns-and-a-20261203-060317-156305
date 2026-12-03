"""Shared pytest configuration: marker registration and the market-data fixture.

Tests marked ``market_data`` load a small real slice of the universe through
``data.data_loader`` and are skipped automatically when ``DATALOADER_API_KEY``
is not set in the environment.
"""

from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: test loads a real slice of market data (requires API keys)"
    )


@pytest.fixture(scope="session")
def market_data_available() -> bool:
    return bool(os.environ.get("DATALOADER_API_KEY")) and bool(os.environ.get("MASSIVE_API_KEY"))


@pytest.fixture(scope="session")
def small_cp_series(request: pytest.FixtureRequest, market_data_available: bool) -> dict:
    """A reduced build_cp_series() result (5 tickers, ~2 months), cached on
    disk between test-session runs via pytest's cache, so repeated test runs
    do not re-download it."""
    if not market_data_available:
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    from src.pipeline import build_cp_series

    return build_cp_series(5, "2017-11-01", "2017-12-29")
