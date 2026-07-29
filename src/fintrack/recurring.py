"""Detection of payments that repeat on a regular schedule.

The detector groups transactions by their normalised merchant key and keeps a
group when both the gaps between occurrences and the charged amounts are
stable enough to look like a standing order, direct debit or subscription.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .categorize import default_categorizer
from .models import Cadence, Category, RecurringPayment

__all__ = ["RecurringDetector", "recurring_to_frame"]


def _coefficient_of_variation(values: np.ndarray) -> float:
    """Return the relative spread of ``values``.

    Args:
        values: Sample of numbers; may be negative.

    Returns:
        Standard deviation divided by the absolute mean, or ``inf`` when the
        mean is zero.
    """
    mean = float(np.mean(values))
    if np.isclose(mean, 0.0):
        return float("inf")
    return float(np.std(values) / abs(mean))


class RecurringDetector:
    """Find repeating payments in a transaction frame.

    Args:
        min_occurrences: How many transactions a merchant needs before it can
            be considered recurring.
        max_interval_variation: Largest allowed coefficient of variation of
            the day-gaps between occurrences.
        max_amount_variation: Largest allowed coefficient of variation of the
            charged amounts.
        cadence_tolerance: Relative slack when snapping the mean gap onto a
            :class:`~fintrack.models.Cadence`.
        include_income: Whether incoming payments such as salary are reported
            alongside outgoing ones.
    """

    def __init__(
        self,
        min_occurrences: int = 3,
        max_interval_variation: float = 0.30,
        max_amount_variation: float = 0.25,
        cadence_tolerance: float = 0.30,
        include_income: bool = True,
    ) -> None:
        if min_occurrences < 3:
            raise ValueError("At least three occurrences are needed to infer a schedule")
        self.min_occurrences = min_occurrences
        self.max_interval_variation = max_interval_variation
        self.max_amount_variation = max_amount_variation
        self.cadence_tolerance = cadence_tolerance
        self.include_income = include_income

    def detect(self, frame: pd.DataFrame) -> list[RecurringPayment]:
        """Find every recurring payment in a transaction frame.

        Args:
            frame: A frame as returned by
                :func:`~fintrack.loader.load_transactions`. If it has no
                ``category`` column, the default categorizer is applied first.

        Returns:
            The detected payments, most expensive per year first.
        """
        work = frame if "category" in frame.columns else default_categorizer().apply(frame)
        found: list[RecurringPayment] = []
        for merchant, group in work.groupby("merchant", sort=False):
            payment = self._inspect(str(merchant), group)
            if payment is None:
                continue
            if not self.include_income and payment.mean_amount > 0:
                continue
            found.append(payment)
        return sorted(found, key=lambda p: p.annual_cost)

    def _inspect(self, merchant: str, group: pd.DataFrame) -> RecurringPayment | None:
        """Test whether one merchant's transactions form a regular schedule.

        Args:
            merchant: The normalised merchant key.
            group: All transactions belonging to that merchant.

        Returns:
            The corresponding :class:`~fintrack.models.RecurringPayment`, or
            ``None`` if the group is too small or too irregular.
        """
        if len(group) < self.min_occurrences:
            return None

        ordered = group.sort_values("date")
        days = ordered["date"].to_numpy(dtype="datetime64[D]").astype("int64")
        gaps = np.diff(days).astype(float)
        if gaps.size == 0 or _coefficient_of_variation(gaps) > self.max_interval_variation:
            return None

        cadence = Cadence.from_days(float(np.mean(gaps)), tolerance=self.cadence_tolerance)
        if cadence is None:
            return None

        amounts = ordered["amount"].to_numpy(dtype=float)
        amount_variation = _coefficient_of_variation(amounts)
        if amount_variation > self.max_amount_variation:
            return None
        if np.any(np.sign(amounts) != np.sign(amounts[0])):
            return None

        return RecurringPayment(
            merchant=merchant,
            category=Category(ordered["category"].mode().iloc[0]),
            cadence=cadence,
            mean_amount=round(float(np.mean(amounts)), 2),
            occurrences=len(ordered),
            first_seen=ordered["date"].iloc[0].date(),
            last_seen=ordered["date"].iloc[-1].date(),
            amount_variation=round(amount_variation, 4),
        )

    def monthly_commitment(self, payments: Sequence[RecurringPayment]) -> float:
        """Sum recurring payments into a signed monthly figure.

        Args:
            payments: Payments as returned by :meth:`detect`.

        Returns:
            The combined monthly cost; negative when outgoings dominate.
        """
        return float(sum(p.annual_cost for p in payments) / 12.0)

    def __repr__(self) -> str:
        """Return a debug representation showing the detector thresholds."""
        return (
            f"RecurringDetector(min_occurrences={self.min_occurrences}, "
            f"max_interval_variation={self.max_interval_variation}, "
            f"max_amount_variation={self.max_amount_variation})"
        )


def recurring_to_frame(payments: Sequence[RecurringPayment]) -> pd.DataFrame:
    """Turn detected payments into a frame for further analysis or plotting.

    Args:
        payments: Payments as returned by :meth:`RecurringDetector.detect`.

    Returns:
        One row per payment with the merchant, category, cadence, mean amount,
        occurrence count and annual cost.
    """
    return pd.DataFrame(
        [
            {
                "merchant": p.merchant,
                "category": p.category.value,
                "cadence": p.cadence.value,
                "mean_amount": p.mean_amount,
                "occurrences": p.occurrences,
                "first_seen": p.first_seen,
                "last_seen": p.last_seen,
                "annual_cost": round(p.annual_cost, 2),
            }
            for p in payments
        ],
        columns=[
            "merchant",
            "category",
            "cadence",
            "mean_amount",
            "occurrences",
            "first_seen",
            "last_seen",
            "annual_cost",
        ],
    )
