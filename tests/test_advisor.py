"""Tests for the savings advisor rules."""

from __future__ import annotations

import pytest

from conftest import make_frame, monthly_series
from fintrack.advisor import Advisor
from fintrack.models import Recommendation


def titles(recommendations) -> str:
    """Join recommendation titles into one searchable string."""
    return " | ".join(r.title for r in recommendations)


def frugal_frame():
    """Return a year where a fifth of a steady income is kept."""
    return make_frame(
        monthly_series("SALARY ACME GMBH", 2000.0, day=28)
        + monthly_series("MIETE WOHNUNG", -500.0, day=1)
        + monthly_series("REWE MARKT", -1100.0, day=10)
    )


def overspending_frame():
    """Return a year with high rent, heavy dining and several subscriptions."""
    rows = (
        monthly_series("SALARY ACME GMBH", 1500.0, day=28)
        + monthly_series("MIETE WOHNUNG", -900.0, day=1)
        + monthly_series("REWE MARKT", -200.0, day=10)
        + monthly_series("PIZZERIA DA MARIO", -400.0, day=12)
        + monthly_series("NETFLIX INTERNATIONAL", -17.99, day=17)
        + monthly_series("SPOTIFY AB", -10.99, day=9)
    )
    return make_frame(rows)


def test_every_rule_returns_a_recommendation_or_nothing():
    advisor = Advisor()
    for recommendation in advisor.advise(overspending_frame()):
        assert isinstance(recommendation, Recommendation)
        assert recommendation.detail
        assert recommendation.annual_saving >= 0


def test_low_savings_rate_and_housing_share_are_flagged():
    report = titles(Advisor().advise(overspending_frame()))
    assert "Savings rate is" in report
    assert "Housing takes" in report


def test_discretionary_and_dining_rules_fire_on_a_heavy_spender():
    report = titles(Advisor().advise(overspending_frame()))
    assert "discretionary" in report
    assert "Eating out" in report


def test_subscriptions_are_listed_with_their_yearly_cost():
    (subscription,) = [
        r for r in Advisor().advise(overspending_frame()) if "subscriptions cost" in r.title
    ]
    assert "netflix international" in subscription.detail
    assert subscription.annual_saving == pytest.approx((17.99 + 10.99) * 12 / 2)


def test_a_healthy_budget_gets_positive_feedback():
    report = titles(Advisor().advise(frugal_frame()))
    assert "on target" in report
    assert "Savings rate is" not in report
    assert "Housing takes" not in report


def test_rising_spending_is_detected():
    rows = monthly_series("SALARY ACME GMBH", 3000.0, day=28)
    for month in range(1, 13):
        amount = -400.0 if month <= 9 else -1200.0
        rows.append((f"2024-{month:02d}-15", "AMAZON MARKETPLACE", amount))
    report = titles(Advisor().advise(make_frame(rows)))
    assert "Spending is up" in report


def test_recommendations_are_sorted_by_priority_then_saving():
    recommendations = Advisor().advise(overspending_frame())
    keys = [(-r.priority, -r.annual_saving) for r in recommendations]
    assert keys == sorted(keys)


def test_thresholds_are_configurable():
    strict = titles(Advisor().advise(overspending_frame()))
    assert "Housing takes" in strict
    assert "discretionary" in strict

    lenient = Advisor(housing_limit=0.99, discretionary_limit=0.99)
    report = titles(lenient.advise(overspending_frame()))
    assert "Housing takes" not in report
    assert "discretionary" not in report


def test_report_formatting():
    advisor = Advisor()
    text = advisor.format_report(advisor.advise(overspending_frame()))
    assert "Combined estimated saving" in text
    assert advisor.format_report([]) == "No recommendations: your spending looks balanced."


def test_advice_on_the_sample_dataset(sample):
    recommendations = Advisor().advise(sample)
    assert recommendations
    assert "Advisor(rules=7" in repr(Advisor())
