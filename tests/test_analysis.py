"""Tests for the shared aggregation helpers."""

from __future__ import annotations

import pytest

from conftest import make_frame
from fintrack.analysis import (
    category_summary,
    ensure_categorised,
    monthly_summary,
    overall_stats,
    top_merchants,
)
from fintrack.models import Category

ROWS = [
    ("2024-01-05", "SALARY ACME GMBH", 2000.0),
    ("2024-01-06", "REWE MARKT", -150.0),
    ("2024-01-20", "REWE MARKT", -150.0),
    ("2024-02-05", "SALARY ACME GMBH", 2000.0),
    ("2024-02-08", "PIZZERIA DA MARIO", -200.0),
]


def test_overall_stats():
    stats = overall_stats(make_frame(ROWS))
    assert stats["transactions"] == 5
    assert stats["income"] == pytest.approx(4000.0)
    assert stats["expenses"] == pytest.approx(500.0)
    assert stats["net"] == pytest.approx(3500.0)
    assert stats["savings_rate"] == pytest.approx(0.875)


def test_category_summary_reports_positive_spend_and_shares():
    summary = category_summary(make_frame(ROWS))
    assert Category.INCOME.value not in summary.index
    assert summary.loc[Category.GROCERIES.value, "total"] == pytest.approx(300.0)
    assert summary.loc[Category.GROCERIES.value, "count"] == 2
    assert summary["share"].sum() == pytest.approx(1.0)
    assert summary.index[0] == Category.GROCERIES.value


def test_category_summary_can_include_income():
    summary = category_summary(make_frame(ROWS), expenses_only=False)
    assert summary.loc[Category.INCOME.value, "total"] == pytest.approx(4000.0)


def test_monthly_summary_splits_income_and_expenses():
    monthly = monthly_summary(make_frame(ROWS))
    assert list(monthly.columns) == ["income", "expenses", "net"]
    assert len(monthly) == 2
    assert monthly["expenses"].iloc[0] == pytest.approx(300.0)
    assert monthly["net"].iloc[1] == pytest.approx(1800.0)


def test_top_merchants_ranks_by_spend():
    ranked = top_merchants(make_frame(ROWS), limit=1)
    assert list(ranked.index) == ["rewe markt"]
    assert ranked.iloc[0]["total"] == pytest.approx(300.0)
    assert ranked.iloc[0]["category"] == Category.GROCERIES.value


def test_ensure_categorised_is_a_no_op_when_already_done():
    frame = make_frame(ROWS)
    assert ensure_categorised(frame) is frame


def test_ensure_categorised_adds_the_column_when_missing():
    frame = make_frame(ROWS).drop(columns=["category"])
    assert "category" in ensure_categorised(frame).columns


def test_sample_shares_sum_to_one(sample):
    assert category_summary(sample)["share"].sum() == pytest.approx(1.0)
