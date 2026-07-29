"""Core data types shared across the package.

The rest of ``fintrack`` works mostly on :mod:`pandas` frames for speed, but a
single transaction is also available as a plain :class:`Transaction` object so
that callers can work with individual records in ordinary Python code.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

__all__ = ["Category", "Cadence", "Transaction", "Recommendation", "RecurringPayment"]


class Category(StrEnum):
    """A spending or income category.

    Values are lowercase strings, so a :class:`Category` can be compared with,
    and written into, a pandas column without any conversion.
    """

    INCOME = "income"
    HOUSING = "housing"
    GROCERIES = "groceries"
    DINING = "dining"
    TRANSPORT = "transport"
    UTILITIES = "utilities"
    SUBSCRIPTIONS = "subscriptions"
    HEALTH = "health"
    SHOPPING = "shopping"
    ENTERTAINMENT = "entertainment"
    SAVINGS = "savings"
    OTHER = "other"

    @property
    def is_discretionary(self) -> bool:
        """Whether spending in this category can plausibly be cut back."""
        return self in {
            Category.DINING,
            Category.SHOPPING,
            Category.ENTERTAINMENT,
            Category.SUBSCRIPTIONS,
        }


class Cadence(StrEnum):
    """How often a recurring payment repeats."""

    WEEKLY = "weekly"
    BIWEEKLY = "biweekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"

    @property
    def days(self) -> int:
        """Nominal length of one period in days."""
        return _CADENCE_DAYS[self]

    @property
    def per_year(self) -> float:
        """How many times this cadence occurs in a calendar year."""
        return _CADENCE_PER_YEAR[self]

    @classmethod
    def from_days(cls, days: float, tolerance: float = 0.30) -> Cadence | None:
        """Classify an average day-gap into a cadence.

        Args:
            days: The observed mean number of days between occurrences.
            tolerance: Maximum allowed relative deviation from the nominal
                period length.

        Returns:
            The closest matching cadence, or ``None`` if nothing fits within
            ``tolerance``.
        """
        best = min(cls, key=lambda c: abs(days - c.days) / c.days)
        return best if abs(days - best.days) / best.days <= tolerance else None


_CADENCE_DAYS: dict[Cadence, int] = {
    Cadence.WEEKLY: 7,
    Cadence.BIWEEKLY: 14,
    Cadence.MONTHLY: 30,
    Cadence.QUARTERLY: 91,
    Cadence.YEARLY: 365,
}

#: Occurrences per calendar year, exact for the calendar-anchored cadences.
_CADENCE_PER_YEAR: dict[Cadence, float] = {
    Cadence.WEEKLY: 365.25 / 7,
    Cadence.BIWEEKLY: 365.25 / 14,
    Cadence.MONTHLY: 12.0,
    Cadence.QUARTERLY: 4.0,
    Cadence.YEARLY: 1.0,
}


@dataclass(frozen=True, slots=True)
class Transaction:
    """A single line on a bank statement.

    Attributes:
        date: Day the transaction was booked.
        description: Raw description text from the bank.
        amount: Signed amount; negative for money leaving the account.
        category: Assigned category, or ``None`` if not categorised yet.
    """

    date: date
    description: str
    amount: float
    category: Category | None = None

    @property
    def is_expense(self) -> bool:
        """Whether money left the account."""
        return self.amount < 0

    @property
    def magnitude(self) -> float:
        """Absolute size of the transaction."""
        return abs(self.amount)

    def __str__(self) -> str:
        """Render the transaction as one aligned statement line."""
        label = self.category.value if self.category else "-"
        return f"{self.date:%Y-%m-%d}  {self.description[:32]:<32}  {self.amount:>10.2f}  {label}"


@dataclass(frozen=True, slots=True)
class RecurringPayment:
    """A payment that repeats on a regular schedule.

    Attributes:
        merchant: Normalised merchant name the payments were grouped under.
        category: Category the merchant's transactions fall into.
        cadence: Detected repetition interval.
        mean_amount: Average signed amount per occurrence.
        occurrences: How many matching transactions were seen.
        first_seen: Date of the earliest occurrence.
        last_seen: Date of the most recent occurrence.
        amount_variation: Coefficient of variation of the amounts; ``0.0``
            means every charge was identical.
    """

    merchant: str
    category: Category
    cadence: Cadence
    mean_amount: float
    occurrences: int
    first_seen: date
    last_seen: date
    amount_variation: float

    @property
    def annual_cost(self) -> float:
        """Signed cost of this payment over a full year."""
        return self.mean_amount * self.cadence.per_year

    @property
    def is_fixed_amount(self) -> bool:
        """Whether every occurrence charged essentially the same amount."""
        return self.amount_variation < 0.02

    def __str__(self) -> str:
        """Render the payment as one aligned report line."""
        return (
            f"{self.merchant[:28]:<28}  {self.cadence.value:<9}  "
            f"{self.mean_amount:>9.2f}  x{self.occurrences:<3}  "
            f"{self.annual_cost:>10.2f}/yr  {self.category.value}"
        )


@dataclass(frozen=True, slots=True)
class Recommendation:
    """A single piece of textual savings advice.

    Attributes:
        title: Short headline.
        detail: Full explanation shown to the user.
        annual_saving: Estimated money saved per year by acting on it.
        priority: Sort key; higher means more important.
    """

    title: str
    detail: str
    annual_saving: float = 0.0
    priority: int = 0

    def __str__(self) -> str:
        """Render the recommendation as a bullet point."""
        head = f"* {self.title}"
        if self.annual_saving > 0:
            head += f"  (up to {self.annual_saving:,.2f}/yr)"
        return f"{head}\n  {self.detail}"
