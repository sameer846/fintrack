"""Aggregations shared by the report, the advisor and the plots.

Every function here takes a categorised transaction frame and returns a plain
pandas object, so results can be printed, plotted or analysed further.
"""

from __future__ import annotations

import pandas as pd

from .categorize import default_categorizer

__all__ = [
    "category_summary",
    "ensure_categorised",
    "monthly_summary",
    "overall_stats",
    "top_merchants",
]


def ensure_categorised(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a frame that definitely has a ``category`` column.

    Args:
        frame: A frame as returned by
            :func:`~fintrack.loader.load_transactions`.

    Returns:
        ``frame`` unchanged if it is already categorised, otherwise a
        categorised copy.
    """
    if "category" in frame.columns and frame["category"].notna().all():
        return frame
    return default_categorizer().apply(frame)


def overall_stats(frame: pd.DataFrame) -> dict[str, float]:
    """Compute headline figures for the whole period.

    Args:
        frame: A transaction frame.

    Returns:
        A mapping with the transaction count, the covered day span, total
        income and expenses, the net result and the monthly averages.
    """
    amounts = frame["amount"]
    days = max((frame["date"].max() - frame["date"].min()).days, 1)
    income = float(amounts[amounts > 0].sum())
    expenses = float(-amounts[amounts < 0].sum())
    months = days / 30.44
    return {
        "transactions": float(len(frame)),
        "days": float(days),
        "income": income,
        "expenses": expenses,
        "net": income - expenses,
        "monthly_income": income / months,
        "monthly_expenses": expenses / months,
        "monthly_net": (income - expenses) / months,
        "savings_rate": (income - expenses) / income if income else 0.0,
    }


def category_summary(frame: pd.DataFrame, expenses_only: bool = True) -> pd.DataFrame:
    """Aggregate spending per category.

    Args:
        frame: A transaction frame.
        expenses_only: Drop income rows and report positive spend figures.

    Returns:
        A frame indexed by category with ``total``, ``count``, ``mean``,
        ``monthly`` and ``share`` columns, largest first.
    """
    work = ensure_categorised(frame)
    if expenses_only:
        work = work.loc[work["amount"] < 0].assign(amount=lambda f: -f["amount"])

    days = max((frame["date"].max() - frame["date"].min()).days, 1)
    months = days / 30.44

    summary = work.groupby("category")["amount"].agg(total="sum", count="count", mean="mean")
    summary["monthly"] = summary["total"] / months
    total = summary["total"].sum()
    summary["share"] = summary["total"] / total if total else 0.0
    return summary.sort_values("total", ascending=False)


def monthly_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate income, expenses and the net result per calendar month.

    Args:
        frame: A transaction frame.

    Returns:
        A frame indexed by month start with ``income``, ``expenses`` (positive)
        and ``net`` columns.
    """
    indexed = frame.set_index("date")["amount"]
    income = indexed.clip(lower=0).resample("MS").sum()
    expenses = -indexed.clip(upper=0).resample("MS").sum()
    return pd.DataFrame({"income": income, "expenses": expenses, "net": income - expenses})


def top_merchants(frame: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Rank merchants by how much money went to them.

    Args:
        frame: A transaction frame.
        limit: How many merchants to return.

    Returns:
        A frame indexed by merchant with ``total`` (positive spend), ``count``
        and ``category`` columns, largest first.
    """
    work = ensure_categorised(frame)
    spend = work.loc[work["amount"] < 0].assign(amount=lambda f: -f["amount"])
    ranked = spend.groupby("merchant").agg(
        total=("amount", "sum"),
        count=("amount", "count"),
        category=("category", lambda s: s.mode().iloc[0]),
    )
    return ranked.sort_values("total", ascending=False).head(limit)
