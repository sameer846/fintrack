"""Tests for the enums and dataclasses in :mod:`fintrack.models`."""

from __future__ import annotations

import datetime as dt

import pytest

from fintrack.models import Cadence, Category, Recommendation, RecurringPayment, Transaction


def test_category_values_are_plain_strings():
    assert Category.GROCERIES == "groceries"
    assert f"{Category.DINING}" == "dining"


def test_discretionary_flag():
    assert Category.DINING.is_discretionary
    assert not Category.HOUSING.is_discretionary


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        (7.2, Cadence.WEEKLY),
        (13.5, Cadence.BIWEEKLY),
        (30.4, Cadence.MONTHLY),
        (366, Cadence.YEARLY),
    ],
)
def test_cadence_classification(days, expected):
    assert Cadence.from_days(days) is expected


def test_cadence_rejects_gaps_that_match_nothing():
    assert Cadence.from_days(3.0) is None
    assert Cadence.from_days(200.0) is None


def test_calendar_cadences_have_exact_yearly_counts():
    assert Cadence.MONTHLY.per_year == 12.0
    assert Cadence.QUARTERLY.per_year == 4.0
    assert Cadence.YEARLY.per_year == 1.0


def test_transaction_helpers():
    debit = Transaction(dt.date(2024, 1, 1), "REWE", -21.5, Category.GROCERIES)
    assert debit.is_expense
    assert debit.magnitude == pytest.approx(21.5)
    assert "groceries" in str(debit)
    assert not Transaction(dt.date(2024, 1, 1), "SALARY", 2500.0).is_expense


def test_transactions_are_hashable_and_comparable():
    first = Transaction(dt.date(2024, 1, 1), "REWE", -1.0)
    second = Transaction(dt.date(2024, 1, 1), "REWE", -1.0)
    assert first == second
    assert len({first, second}) == 1


def test_recurring_payment_annual_cost_and_fixed_flag():
    payment = RecurringPayment(
        merchant="spotify ab",
        category=Category.SUBSCRIPTIONS,
        cadence=Cadence.MONTHLY,
        mean_amount=-10.99,
        occurrences=12,
        first_seen=dt.date(2024, 1, 9),
        last_seen=dt.date(2024, 12, 9),
        amount_variation=0.0,
    )
    assert payment.annual_cost == pytest.approx(-131.88)
    assert payment.is_fixed_amount
    assert "spotify ab" in str(payment)


def test_recommendation_renders_the_saving_when_there_is_one():
    assert "120.00" in str(Recommendation("Cut it", "detail", annual_saving=120.0))
    assert "(" not in str(Recommendation("Nothing to do", "detail"))
