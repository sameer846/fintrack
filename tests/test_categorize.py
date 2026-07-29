"""Tests for the categorizer hierarchy."""

from __future__ import annotations

import pytest

from conftest import make_frame
from fintrack.categorize import (
    Categorizer,
    KeywordCategorizer,
    RegexCategorizer,
    default_categorizer,
)
from fintrack.models import Category


@pytest.fixture(params=["keyword", "regex"])
def categorizer(request) -> Categorizer:
    """Run the shared behaviour tests against both implementations."""
    if request.param == "keyword":
        return KeywordCategorizer()
    return RegexCategorizer.from_keywords()


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("REWE MARKT", Category.GROCERIES),
        ("MIETE WOHNUNG BERLIN", Category.HOUSING),
        ("SPOTIFY AB CARD PAYMENT 4471", Category.SUBSCRIPTIONS),
        ("APOTHEKE AM PLATZ", Category.HEALTH),
        ("SALARY ACME GMBH", Category.INCOME),
    ],
)
def test_known_merchants_are_classified(categorizer, description, expected):
    assert categorizer.categorize(description, -10.0) is expected


def test_unknown_expense_falls_back_to_other(categorizer):
    assert categorizer.categorize("QQQ ZZZ", -10.0) is Category.OTHER


def test_unknown_credit_is_treated_as_income(categorizer):
    assert categorizer.categorize("QQQ ZZZ", 250.0) is Category.INCOME


def test_custom_fallback_is_respected():
    categorizer = KeywordCategorizer(fallback=Category.SHOPPING)
    assert categorizer.categorize("QQQ ZZZ", -10.0) is Category.SHOPPING


def test_keywords_can_be_extended():
    categorizer = KeywordCategorizer().add(Category.DINING, "kantine")
    assert categorizer.categorize("KANTINE UNI", -4.5) is Category.DINING


def test_apply_fills_the_category_column():
    frame = make_frame(
        [("2024-01-01", "REWE MARKT", -30.0), ("2024-01-02", "SALARY ACME GMBH", 2000.0)]
    )
    assert list(frame["category"]) == [Category.GROCERIES.value, Category.INCOME.value]


def test_apply_keeps_existing_categories_unless_overwriting():
    frame = make_frame([("2024-01-01", "REWE MARKT", -30.0)])
    frame.loc[0, "category"] = Category.DINING.value

    kept = default_categorizer().apply(frame)
    assert kept.loc[0, "category"] == Category.DINING.value

    redone = default_categorizer().apply(frame, overwrite=True)
    assert redone.loc[0, "category"] == Category.GROCERIES.value


def test_apply_does_not_mutate_the_input():
    frame = make_frame([("2024-01-01", "REWE MARKT", -30.0)]).drop(columns=["category"])
    default_categorizer().apply(frame)
    assert "category" not in frame.columns


def test_regex_matches_on_word_boundaries_where_a_substring_would_not():
    categorizer = RegexCategorizer({Category.ENTERTAINMENT: r"\bbar\b"})
    assert categorizer.match("BAR NACHTEULE") is Category.ENTERTAINMENT
    assert categorizer.match("BARBERSHOP") is None


def test_repr_reports_the_rule_count():
    assert "KeywordCategorizer(rules=" in repr(KeywordCategorizer())


def test_the_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Categorizer()


def test_sample_dataset_is_fully_classified(sample):
    assert sample["category"].notna().all()
    assert (sample["category"] == Category.OTHER.value).sum() == 0
