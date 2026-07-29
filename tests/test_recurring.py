"""Tests for recurring-payment detection."""

from __future__ import annotations

import pytest

from conftest import make_frame, monthly_series
from fintrack.models import Cadence, Category
from fintrack.recurring import RecurringDetector, recurring_to_frame


def test_a_fixed_monthly_charge_is_detected():
    frame = make_frame(monthly_series("SPOTIFY AB", -10.99))
    (payment,) = RecurringDetector().detect(frame)
    assert payment.merchant == "spotify ab"
    assert payment.cadence is Cadence.MONTHLY
    assert payment.mean_amount == pytest.approx(-10.99)
    assert payment.occurrences == 12
    assert payment.is_fixed_amount
    assert payment.category is Category.SUBSCRIPTIONS
    assert payment.annual_cost == pytest.approx(-131.88)


def test_two_occurrences_are_not_enough():
    frame = make_frame(monthly_series("SPOTIFY AB", -10.99, months=2))
    assert RecurringDetector().detect(frame) == []


def test_irregular_gaps_are_rejected():
    frame = make_frame(
        [
            ("2024-01-01", "REWE MARKT", -20.0),
            ("2024-01-02", "REWE MARKT", -20.0),
            ("2024-06-01", "REWE MARKT", -20.0),
            ("2024-11-30", "REWE MARKT", -20.0),
        ]
    )
    assert RecurringDetector().detect(frame) == []


def test_wildly_varying_amounts_are_rejected():
    rows = monthly_series("REWE MARKT", -20.0)
    rows = [(date, name, amount * (1 + index)) for index, (date, name, amount) in enumerate(rows)]
    assert RecurringDetector().detect(make_frame(rows)) == []


def test_sign_flips_are_rejected():
    rows = monthly_series("SOME MERCHANT", -50.0)
    rows[3] = (rows[3][0], rows[3][1], 50.0)
    assert RecurringDetector().detect(make_frame(rows)) == []


def test_quarterly_and_weekly_cadences():
    dates = ("2024-01-20", "2024-04-20", "2024-07-20", "2024-10-19")
    quarterly = make_frame([(d, "KFZ VERSICHERUNG", -142.0) for d in dates])
    (payment,) = RecurringDetector().detect(quarterly)
    assert payment.cadence is Cadence.QUARTERLY

    weekly = make_frame(
        [
            (f"2024-0{1 + (i * 7) // 31}-{1 + (i * 7) % 31:02d}", "WOCHENMARKT", -18.0)
            for i in range(8)
        ]
    )
    detected = RecurringDetector().detect(weekly)
    assert detected and detected[0].cadence is Cadence.WEEKLY


def test_income_can_be_excluded():
    frame = make_frame(monthly_series("SALARY ACME GMBH", 2500.0))
    assert RecurringDetector().detect(frame)
    assert RecurringDetector(include_income=False).detect(frame) == []


def test_results_are_sorted_most_expensive_first():
    frame = make_frame(
        monthly_series("SPOTIFY AB", -10.99, day=9) + monthly_series("MIETE WOHNUNG", -900.0, day=1)
    )
    payments = RecurringDetector().detect(frame)
    assert [p.merchant for p in payments] == ["miete wohnung", "spotify ab"]


def test_monthly_commitment_sums_the_annual_costs():
    frame = make_frame(
        monthly_series("SPOTIFY AB", -10.99, day=9) + monthly_series("SALARY ACME", 2000.0, day=28)
    )
    detector = RecurringDetector()
    payments = detector.detect(frame)
    assert detector.monthly_commitment(payments) == pytest.approx(2000.0 - 10.99, abs=0.01)


def test_detector_rejects_a_nonsensical_threshold():
    with pytest.raises(ValueError, match="three occurrences"):
        RecurringDetector(min_occurrences=2)


def test_frame_export_has_the_documented_columns():
    payments = RecurringDetector().detect(make_frame(monthly_series("SPOTIFY AB", -10.99)))
    exported = recurring_to_frame(payments)
    assert list(exported.columns) == [
        "merchant",
        "category",
        "cadence",
        "mean_amount",
        "occurrences",
        "first_seen",
        "last_seen",
        "annual_cost",
    ]
    assert recurring_to_frame([]).empty


def test_sample_dataset_yields_the_planted_standing_orders(sample):
    merchants = {p.merchant for p in RecurringDetector().detect(sample)}
    assert {"miete wohnung berlin", "spotify ab", "salary acme gmbh"} <= merchants
