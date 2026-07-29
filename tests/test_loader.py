"""Tests for CSV loading, validation and merchant normalisation."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from fintrack.loader import (
    REQUIRED_COLUMNS,
    TransactionDataError,
    frame_to_transactions,
    load_transactions,
    normalise_merchant,
    sample_data_path,
    transactions_to_frame,
)
from fintrack.models import Category, Transaction

GOOD_CSV = """date,description,amount
2024-01-05,REWE MARKT,-32.10
2024-01-03,SALARY ACME GMBH,2500.00
2024-01-09,SPOTIFY AB CARD PAYMENT 4471,-10.99
"""


def test_sample_dataset_is_shipped_and_loadable():
    assert sample_data_path().is_file()
    frame = load_transactions()
    assert len(frame) > 500
    assert list(frame.columns) == ["date", "description", "merchant", "amount"]


def test_rows_are_sorted_and_typed(csv_file):
    frame = load_transactions(csv_file(GOOD_CSV))
    assert frame["date"].is_monotonic_increasing
    assert frame["date"].dtype.kind == "M"
    assert frame["amount"].dtype.kind == "f"
    assert frame["amount"].iloc[0] == pytest.approx(2500.0)


def test_missing_column_is_reported(csv_file):
    path = csv_file("date,description\n2024-01-01,REWE\n")
    with pytest.raises(TransactionDataError, match="amount"):
        load_transactions(path)


def test_unparseable_rows_are_dropped(csv_file):
    path = csv_file("date,description,amount\nnot-a-date,X,-1\n2024-02-02,REWE,-5.00\n")
    frame = load_transactions(path)
    assert len(frame) == 1


def test_file_with_no_usable_rows_raises(csv_file):
    path = csv_file("date,description,amount\nnot-a-date,X,not-a-number\n")
    with pytest.raises(TransactionDataError, match="no rows"):
        load_transactions(path)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_transactions("does-not-exist.csv")


def test_existing_category_column_is_kept_and_unknowns_normalised(csv_file):
    path = csv_file(
        "date,description,amount,category\n"
        "2024-01-01,REWE,-5.00,Groceries\n"
        "2024-01-02,MYSTERY,-5.00,nonsense\n"
    )
    frame = load_transactions(path)
    assert list(frame["category"]) == [Category.GROCERIES.value, Category.OTHER.value]


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("CARD PAYMENT SPOTIFY AB 4471", "spotify ab"),
        ("Spotify AB", "spotify ab"),
        ("DIRECT DEBIT FITNESSSTUDIO MCFIT", "fitnessstudio mcfit"),
        ("12345", "unknown"),
        ("", "unknown"),
    ],
)
def test_merchant_normalisation(description, expected):
    assert normalise_merchant(description) == expected


def test_required_columns_are_the_documented_three():
    assert REQUIRED_COLUMNS == ("date", "description", "amount")


def test_round_trip_through_transaction_objects():
    original = [
        Transaction(dt.date(2024, 3, 1), "MIETE WOHNUNG", -900.0, Category.HOUSING),
        Transaction(dt.date(2024, 3, 2), "REWE MARKT", -21.5, Category.GROCERIES),
    ]
    frame = transactions_to_frame(original)
    assert isinstance(frame, pd.DataFrame)
    assert frame_to_transactions(frame) == original


def test_empty_sequence_cannot_become_a_frame():
    with pytest.raises(TransactionDataError):
        transactions_to_frame([])
