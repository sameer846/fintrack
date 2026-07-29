"""Matplotlib visualisations of a transaction history.

Every plotting function accepts an optional ``ax`` and returns the axes it drew
on, so figures can be composed in a notebook::

    fig, (left, right) = plt.subplots(1, 2)
    plot_category_spending(frame, ax=left)
    plot_monthly_cashflow(frame, ax=right)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .analysis import category_summary, monthly_summary
from .forecast import Forecaster, RecurringAwareForecaster, balance_history

__all__ = [
    "plot_balance_forecast",
    "plot_category_spending",
    "plot_monthly_cashflow",
    "save_all",
]

#: Colours reused across the plots so the figures read as one set.
_INK = "#1f2933"
_ACCENT = "#2f6f9f"
_POSITIVE = "#3f8f6f"
_NEGATIVE = "#b4573f"
_MUTED = "#9aa5b1"


def _axes(ax: Axes | None, figsize: tuple[float, float]) -> Axes:
    """Return the axes to draw on, creating a figure when none was given.

    Args:
        ax: Axes supplied by the caller, or ``None``.
        figsize: Size of the figure created when ``ax`` is ``None``.

    Returns:
        The axes to draw on.
    """
    if ax is not None:
        return ax
    _, created = plt.subplots(figsize=figsize)
    return created


def _style(ax: Axes) -> Axes:
    """Apply the shared visual style to an axes.

    Args:
        ax: The axes to restyle.

    Returns:
        The same axes, for chaining.
    """
    ax.grid(axis="y", color=_MUTED, alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_INK, labelsize=9)
    return ax


def plot_category_spending(
    frame: pd.DataFrame,
    ax: Axes | None = None,
    limit: int = 10,
) -> Axes:
    """Draw average monthly spending per category as a horizontal bar chart.

    Args:
        frame: A frame as returned by
            :func:`~fintrack.loader.load_transactions`.
        ax: Axes to draw on; a new figure is created when omitted.
        limit: How many categories to show.

    Returns:
        The axes that were drawn on.
    """
    summary = category_summary(frame).head(limit).iloc[::-1]
    ax = _style(_axes(ax, (8.0, 4.5)))
    ax.barh(summary.index.astype(str), summary["monthly"], color=_ACCENT)
    for label, value in zip(summary.index.astype(str), summary["monthly"], strict=True):
        ax.text(value, label, f"  {value:,.0f}", va="center", fontsize=8, color=_INK)
    ax.set_xlabel("average spending per month")
    ax.set_title("Where the money goes", color=_INK, loc="left")
    ax.margins(x=0.15)
    return ax


def plot_monthly_cashflow(frame: pd.DataFrame, ax: Axes | None = None) -> Axes:
    """Draw income, expenses and the net result per month.

    Args:
        frame: A transaction frame.
        ax: Axes to draw on; a new figure is created when omitted.

    Returns:
        The axes that were drawn on.
    """
    monthly = monthly_summary(frame)
    ax = _style(_axes(ax, (9.0, 4.5)))
    width = 12.0
    offsets = pd.to_datetime(monthly.index)
    ax.bar(
        offsets - pd.Timedelta(days=6), monthly["income"], width, color=_POSITIVE, label="income"
    )
    ax.bar(
        offsets + pd.Timedelta(days=6),
        monthly["expenses"],
        width,
        color=_NEGATIVE,
        label="expenses",
    )
    ax.plot(offsets, monthly["net"], color=_INK, linewidth=1.6, marker="o", ms=3, label="net")
    ax.axhline(0, color=_MUTED, linewidth=0.8)
    ax.set_ylabel("amount per month")
    ax.set_title("Monthly cash flow", color=_INK, loc="left")
    ax.legend(frameon=False, fontsize=9, ncol=3)
    return ax


def plot_balance_forecast(
    frame: pd.DataFrame,
    ax: Axes | None = None,
    days: int = 180,
    starting_balance: float = 0.0,
    forecaster: Forecaster | None = None,
) -> Axes:
    """Draw the historical balance and its projection.

    Args:
        frame: A transaction frame.
        ax: Axes to draw on; a new figure is created when omitted.
        days: How far ahead to project.
        starting_balance: Balance before the first transaction.
        forecaster: Forecaster to use. Defaults to a
            :class:`~fintrack.forecast.RecurringAwareForecaster`.

    Returns:
        The axes that were drawn on.
    """
    model = forecaster or RecurringAwareForecaster(starting_balance)
    model.fit(frame)
    history = balance_history(frame, model.starting_balance)
    projection = model.predict(days)

    ax = _style(_axes(ax, (9.0, 4.5)))
    ax.plot(history.index, history.to_numpy(), color=_ACCENT, linewidth=1.4, label="history")
    ax.plot(
        projection.index,
        projection.to_numpy(),
        color=_NEGATIVE,
        linewidth=1.4,
        linestyle="--",
        label=f"forecast ({days}d)",
    )
    ax.axvline(history.index[-1], color=_MUTED, linewidth=0.8)
    ax.axhline(0, color=_MUTED, linewidth=0.8)
    ax.fill_between(
        projection.index,
        projection.to_numpy(),
        0,
        color=_NEGATIVE,
        alpha=0.08,
    )
    ax.set_ylabel("balance")
    ax.set_title("Balance history and forecast", color=_INK, loc="left")
    ax.legend(frameon=False, fontsize=9)
    return ax


def save_all(
    frame: pd.DataFrame,
    directory: str | Path = "plots",
    days: int = 180,
    starting_balance: float = 0.0,
) -> list[Path]:
    """Render every plot to PNG files.

    Args:
        frame: A transaction frame.
        directory: Directory the files are written to; created if missing.
        days: Forecast horizon passed to :func:`plot_balance_forecast`.
        starting_balance: Balance before the first transaction.

    Returns:
        The paths of the written files, in the order they were rendered.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("categories.png", lambda ax: plot_category_spending(frame, ax=ax)),
        ("cashflow.png", lambda ax: plot_monthly_cashflow(frame, ax=ax)),
        (
            "forecast.png",
            lambda ax: plot_balance_forecast(
                frame, ax=ax, days=days, starting_balance=starting_balance
            ),
        ),
    ]

    written: list[Path] = []
    for name, draw in jobs:
        figure: Figure
        figure, ax = plt.subplots(figsize=(9.0, 4.5))
        draw(ax)
        figure.tight_layout()
        path = target / name
        figure.savefig(path, dpi=140)
        plt.close(figure)
        written.append(path)
    return written
