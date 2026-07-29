"""Turning the analysis results into plain-language savings advice.

:class:`Advisor` runs a list of small, independent rules over a transaction
frame. Each rule either stays quiet or returns one
:class:`~fintrack.models.Recommendation`, and the advisor sorts what comes
back by priority and estimated yearly saving.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

from .analysis import category_summary, ensure_categorised, monthly_summary, overall_stats
from .models import Category, Recommendation, RecurringPayment
from .recurring import RecurringDetector

__all__ = ["Advisor"]

#: Signature every advisor rule follows.
Rule = Callable[["Advisor", pd.DataFrame], Recommendation | None]


class Advisor:
    """Generate savings recommendations for a transaction history.

    Args:
        target_savings_rate: Share of income the user should keep, used by the
            savings-rate rule.
        discretionary_limit: Share of total spending above which
            discretionary categories are called out.
        housing_limit: Share of income above which housing is called out.
        emergency_months: Months of expenses a healthy buffer should cover.
        detector: Detector used to find standing orders. Defaults to a
            :class:`~fintrack.recurring.RecurringDetector` with its standard
            thresholds.
    """

    def __init__(
        self,
        target_savings_rate: float = 0.20,
        discretionary_limit: float = 0.25,
        housing_limit: float = 0.33,
        emergency_months: float = 3.0,
        detector: RecurringDetector | None = None,
    ) -> None:
        self.target_savings_rate = target_savings_rate
        self.discretionary_limit = discretionary_limit
        self.housing_limit = housing_limit
        self.emergency_months = emergency_months
        self.detector = detector or RecurringDetector()
        self.payments_: list[RecurringPayment] = []

    @property
    def rules(self) -> tuple[Rule, ...]:
        """The rules this advisor runs, in declaration order."""
        return (
            Advisor._rule_savings_rate,
            Advisor._rule_housing_share,
            Advisor._rule_discretionary,
            Advisor._rule_subscriptions,
            Advisor._rule_dining_vs_groceries,
            Advisor._rule_spending_trend,
            Advisor._rule_emergency_buffer,
        )

    def advise(self, frame: pd.DataFrame) -> list[Recommendation]:
        """Run every rule and return the recommendations that fired.

        Args:
            frame: A frame as returned by
                :func:`~fintrack.loader.load_transactions`.

        Returns:
            Recommendations sorted by priority, then by estimated yearly
            saving, most important first.
        """
        work = ensure_categorised(frame)
        self.payments_ = self.detector.detect(work)
        found = [rule(self, work) for rule in self.rules]
        return sorted(
            (r for r in found if r is not None),
            key=lambda r: (-r.priority, -r.annual_saving),
        )

    def _rule_savings_rate(self, frame: pd.DataFrame) -> Recommendation | None:
        """Compare the realised savings rate against the target.

        Args:
            frame: A categorised transaction frame.

        Returns:
            A recommendation, or ``None`` when the target is met.
        """
        stats = overall_stats(frame)
        rate = stats["savings_rate"]
        if rate >= self.target_savings_rate:
            return Recommendation(
                title=f"Your savings rate of {rate:.0%} is on target",
                detail=(
                    f"You keep {stats['monthly_net']:,.2f} of {stats['monthly_income']:,.2f} "
                    "income per month. Consider moving the surplus into a savings or "
                    "investment account so it does not sit idle."
                ),
                priority=1,
            )
        gap = (self.target_savings_rate - rate) * stats["income"] / (stats["days"] / 365.25)
        return Recommendation(
            title=f"Savings rate is {rate:.0%}, below the {self.target_savings_rate:.0%} target",
            detail=(
                f"You spend {stats['monthly_expenses']:,.2f} of {stats['monthly_income']:,.2f} "
                f"income per month. Cutting {gap / 12:,.2f} per month would reach the target."
            ),
            annual_saving=max(gap, 0.0),
            priority=5,
        )

    def _rule_housing_share(self, frame: pd.DataFrame) -> Recommendation | None:
        """Flag housing costs that eat too much of the income.

        Args:
            frame: A categorised transaction frame.

        Returns:
            A recommendation, or ``None`` when housing is affordable.
        """
        stats = overall_stats(frame)
        housing = float(-frame.loc[frame["category"] == Category.HOUSING, "amount"].sum())
        if not stats["income"] or housing <= 0:
            return None
        share = housing / stats["income"]
        if share <= self.housing_limit:
            return None
        excess = (share - self.housing_limit) * stats["income"] / (stats["days"] / 365.25)
        return Recommendation(
            title=f"Housing takes {share:.0%} of your income",
            detail=(
                f"A common guideline is to keep housing below {self.housing_limit:.0%}. "
                f"You are {excess / 12:,.2f} per month above that line, which limits how "
                "much the other rules below can help. Renegotiating rent or subletting "
                "has more leverage than any single subscription."
            ),
            annual_saving=excess,
            priority=4,
        )

    def _rule_discretionary(self, frame: pd.DataFrame) -> Recommendation | None:
        """Flag discretionary spending that dominates the budget.

        Args:
            frame: A categorised transaction frame.

        Returns:
            A recommendation, or ``None`` when discretionary spending is modest.
        """
        summary = category_summary(frame)
        discretionary = [c for c in summary.index if Category(c).is_discretionary]
        if not discretionary:
            return None
        share = float(summary.loc[discretionary, "share"].sum())
        if share <= self.discretionary_limit:
            return None
        monthly = float(summary.loc[discretionary, "monthly"].sum())
        biggest = summary.loc[discretionary, "monthly"].idxmax()
        return Recommendation(
            title=f"{share:.0%} of your spending is discretionary",
            detail=(
                f"Dining, shopping, entertainment and subscriptions cost {monthly:,.2f} per "
                f"month, the largest being {biggest}. Trimming a fifth of this is realistic "
                "and does not touch any fixed cost."
            ),
            annual_saving=monthly * 12 * 0.20,
            priority=3,
        )

    def _rule_subscriptions(self, frame: pd.DataFrame) -> Recommendation | None:
        """Summarise the cost of detected subscriptions.

        Args:
            frame: A categorised transaction frame.

        Returns:
            A recommendation, or ``None`` when no subscriptions were detected.
        """
        subs = [
            p for p in self.payments_ if p.mean_amount < 0 and p.category == Category.SUBSCRIPTIONS
        ]
        if not subs:
            return None
        yearly = -sum(p.annual_cost for p in subs)
        listed = ", ".join(f"{p.merchant} ({-p.mean_amount:,.2f}/{p.cadence.value})" for p in subs)
        return Recommendation(
            title=f"{len(subs)} recurring subscriptions cost {yearly:,.2f} per year",
            detail=(
                f"Detected: {listed}. Each one renews silently, so cancelling the ones you "
                "no longer use is the cheapest saving available: half of this is "
                f"{yearly / 2:,.2f} a year for a few minutes of work."
            ),
            annual_saving=yearly * 0.5,
            priority=4,
        )

    def _rule_dining_vs_groceries(self, frame: pd.DataFrame) -> Recommendation | None:
        """Compare eating out against cooking at home.

        Args:
            frame: A categorised transaction frame.

        Returns:
            A recommendation, or ``None`` when dining is not disproportionate.
        """
        summary = category_summary(frame)
        if Category.DINING not in summary.index or Category.GROCERIES not in summary.index:
            return None
        dining = float(summary.loc[Category.DINING, "monthly"])
        groceries = float(summary.loc[Category.GROCERIES, "monthly"])
        if dining < 0.4 * groceries:
            return None
        count = int(summary.loc[Category.DINING, "count"])
        months = max(overall_stats(frame)["days"] / 30.44, 1.0)
        return Recommendation(
            title=f"Eating out costs {dining:,.2f} a month",
            detail=(
                f"That is {dining / groceries:.0%} of your grocery bill across roughly "
                f"{count / months:.0f} meals out per month. Replacing one in three with a "
                "cooked meal keeps the habit and still saves money."
            ),
            annual_saving=dining * 12 / 3,
            priority=2,
        )

    def _rule_spending_trend(self, frame: pd.DataFrame) -> Recommendation | None:
        """Detect whether spending is drifting upwards.

        Args:
            frame: A categorised transaction frame.

        Returns:
            A recommendation, or ``None`` when there is no clear upward drift
            or the history is too short.
        """
        monthly = monthly_summary(frame)
        if len(monthly) < 8:
            return None
        recent = float(monthly["expenses"].iloc[-3:].mean())
        earlier = float(monthly["expenses"].iloc[-9:-3].mean())
        if earlier <= 0 or recent <= earlier * 1.05:
            return None
        growth = recent / earlier - 1
        return Recommendation(
            title=f"Spending is up {growth:.0%} over the last three months",
            detail=(
                f"You now spend {recent:,.2f} a month against {earlier:,.2f} in the six "
                "months before that. Check whether this is a one-off purchase or a habit "
                "that has quietly become permanent."
            ),
            annual_saving=(recent - earlier) * 12,
            priority=3,
        )

    def _rule_emergency_buffer(self, frame: pd.DataFrame) -> Recommendation | None:
        """Check whether the net result covers an emergency buffer.

        Args:
            frame: A categorised transaction frame.

        Returns:
            A recommendation about the buffer, or ``None`` when there are no
            expenses to cover.
        """
        stats = overall_stats(frame)
        if stats["monthly_expenses"] <= 0:
            return None
        needed = stats["monthly_expenses"] * self.emergency_months
        accumulated = max(stats["net"], 0.0)
        if accumulated >= needed:
            covered = accumulated / stats["monthly_expenses"]
            return Recommendation(
                title=f"You have banked {covered:.1f} months of expenses",
                detail=(
                    f"The {needed:,.2f} emergency buffer is covered. Money beyond it earns "
                    "nothing in a current account; a savings plan is the obvious next step."
                ),
                priority=1,
            )
        monthly_net = stats["monthly_net"]
        if monthly_net <= 0:
            detail = (
                f"You need {needed:,.2f} to cover {self.emergency_months:.0f} months of "
                "expenses, but you currently spend more than you earn. Fixing the shortfall "
                "comes before building the buffer."
            )
        else:
            detail = (
                f"You need {needed:,.2f} to cover {self.emergency_months:.0f} months of "
                f"expenses and are saving {monthly_net:,.2f} a month, so the buffer is "
                f"about {(needed - accumulated) / monthly_net:.0f} months away."
            )
        return Recommendation(
            title=f"Emergency buffer is {accumulated / needed:.0%} funded",
            detail=detail,
            priority=5,
        )

    def format_report(self, recommendations: Sequence[Recommendation]) -> str:
        """Render recommendations as printable text.

        Args:
            recommendations: The recommendations to render.

        Returns:
            A newline-separated report, or a friendly note when the list is
            empty.
        """
        if not recommendations:
            return "No recommendations: your spending looks balanced."
        total = sum(r.annual_saving for r in recommendations)
        body = "\n\n".join(str(r) for r in recommendations)
        return f"{body}\n\nCombined estimated saving: {total:,.2f} per year."

    def __repr__(self) -> str:
        """Return a debug representation showing the rule count."""
        return f"Advisor(rules={len(self.rules)}, target_savings_rate={self.target_savings_rate})"
