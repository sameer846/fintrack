"""Shared fixtures for the fintrack test suite."""

from __future__ import annotations

import pandas as pd
import pytest

from fintrack.categorize import default_categorizer
from fintrack.loader import load_transactions


def make_frame(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Build a categorised transaction frame from ``(date, description, amount)`` tuples.

    Args:
        rows: The transactions to include.

    Returns:
        A frame in the same shape :func:`fintrack.load_transactions` returns.
    """
    from fintrack.loader import _clean

    raw = pd.DataFrame(rows, columns=["date", "description", "amount"])
    return default_categorizer().apply(_clean(raw))


def monthly_series(
    description: str,
    amount: float,
    months: int = 12,
    day: int = 5,
    start_year: int = 2024,
) -> list[tuple[str, str, float]]:
    """Build a run of transactions repeating on the same day each month.

    Args:
        description: Description used for every occurrence.
        amount: Signed amount charged each time.
        months: How many occurrences to generate.
        day: Day of the month the payment falls on.
        start_year: Year the run starts in.

    Returns:
        Rows suitable for :func:`make_frame`.
    """
    dates = pd.date_range(f"{start_year}-01-{day:02d}", periods=months, freq="MS") + pd.Timedelta(
        days=day - 1
    )
    return [(d.strftime("%Y-%m-%d"), description, amount) for d in dates]


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    """Return the bundled sample dataset, categorised."""
    return default_categorizer().apply(load_transactions())


@pytest.fixture
def csv_file(tmp_path):
    """Return a factory writing CSV text to a temporary file."""

    def write(text: str, name: str = "transactions.csv"):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    return write
