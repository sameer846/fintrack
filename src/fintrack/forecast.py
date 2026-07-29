"""Projecting the account balance into the future.

Two strategies share one interface:

* :class:`LinearForecaster` fits a straight line through the recent balance
  history -- fast, and a good sanity check.
* :class:`RecurringAwareForecaster` separates the known standing orders from
  the noisy day-to-day spending and replays the standing orders on their real
  due dates, which reproduces the monthly saw-tooth a straight line cannot.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from .recurring import RecurringDetector

__all__ = ["Forecaster", "LinearForecaster", "RecurringAwareForecaster", "balance_history"]


def balance_history(frame: pd.DataFrame, starting_balance: float = 0.0) -> pd.Series:
    """Build a daily balance series from a transaction frame.

    Days without transactions are filled forward, so the result has one entry
    per calendar day between the first and the last transaction.

    Args:
        frame: A frame as returned by
            :func:`~fintrack.loader.load_transactions`.
        starting_balance: Balance on the day before the first transaction.

    Returns:
        A float series named ``balance`` indexed by date.
    """
    daily = frame.set_index("date")["amount"].resample("D").sum()
    series = starting_balance + daily.cumsum()
    series.name = "balance"
    return series.astype(float)


class Forecaster(ABC):
    """Base class for balance forecasters.

    Subclasses implement :meth:`_projected_flows`; the base class handles
    fitting bookkeeping and turns projected daily flows into a balance curve.

    Args:
        starting_balance: Balance before the first transaction in the history.
    """

    def __init__(self, starting_balance: float = 0.0) -> None:
        self.starting_balance = starting_balance
        self.history_: pd.Series | None = None
        self.frame_: pd.DataFrame | None = None

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has been called."""
        return self.history_ is not None

    @property
    def last_balance(self) -> float:
        """Balance on the last day of the fitted history.

        Raises:
            RuntimeError: If the forecaster has not been fitted.
        """
        return float(self._history().iloc[-1])

    @property
    def last_date(self) -> pd.Timestamp:
        """Last day covered by the fitted history.

        Raises:
            RuntimeError: If the forecaster has not been fitted.
        """
        return pd.Timestamp(self._history().index[-1])

    def fit(self, frame: pd.DataFrame) -> Forecaster:
        """Learn the spending pattern from a transaction frame.

        Args:
            frame: A frame as returned by
                :func:`~fintrack.loader.load_transactions`.

        Returns:
            ``self``, so calls can be chained with :meth:`predict`.
        """
        self.frame_ = frame
        self.history_ = balance_history(frame, self.starting_balance)
        return self

    def predict(self, days: int = 90) -> pd.Series:
        """Project the balance forward.

        Args:
            days: How many days beyond the end of the history to project.

        Returns:
            A float series named ``balance`` indexed by the future dates.

        Raises:
            ValueError: If ``days`` is not positive.
            RuntimeError: If the forecaster has not been fitted.
        """
        if days <= 0:
            raise ValueError("days must be positive")
        start = self.last_date + pd.Timedelta(days=1)
        dates = pd.date_range(start, periods=days, freq="D")
        flows = np.asarray(self._projected_flows(dates), dtype=float)
        series = pd.Series(self.last_balance + np.cumsum(flows), index=dates, name="balance")
        return series

    def monthly_net(self) -> float:
        """Return the average net cash flow per 30 days over the history.

        Returns:
            A signed amount; positive means the account grows.

        Raises:
            RuntimeError: If the forecaster has not been fitted.
        """
        history = self._history()
        span = max((history.index[-1] - history.index[0]).days, 1)
        return float((history.iloc[-1] - history.iloc[0]) / span * 30.0)

    @abstractmethod
    def _projected_flows(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """Return the projected net cash flow for each date.

        Args:
            dates: The future days to project, in ascending order.

        Returns:
            One signed flow per date.
        """

    def _history(self) -> pd.Series:
        """Return the fitted history.

        Returns:
            The daily balance series produced by :meth:`fit`.

        Raises:
            RuntimeError: If the forecaster has not been fitted.
        """
        if self.history_ is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted before use")
        return self.history_

    def __repr__(self) -> str:
        """Return a debug representation showing the fitted state."""
        state = "fitted" if self.is_fitted else "unfitted"
        return f"{type(self).__name__}({state})"


class LinearForecaster(Forecaster):
    """Extrapolate the balance with a straight line.

    Args:
        starting_balance: Balance before the first transaction.
        window: Number of trailing days the line is fitted on. ``None`` uses
            the whole history.
    """

    def __init__(self, starting_balance: float = 0.0, window: int | None = 365) -> None:
        super().__init__(starting_balance)
        self.window = window
        self.slope_: float = 0.0

    def fit(self, frame: pd.DataFrame) -> LinearForecaster:
        """Fit the daily slope of the balance curve.

        Args:
            frame: A transaction frame.

        Returns:
            ``self``.
        """
        super().fit(frame)
        history = self._history()
        recent = history if self.window is None else history.iloc[-self.window :]
        if len(recent) < 2:
            self.slope_ = 0.0
        else:
            x = np.arange(len(recent), dtype=float)
            self.slope_ = float(np.polyfit(x, recent.to_numpy(dtype=float), 1)[0])
        return self

    def _projected_flows(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """Return a constant daily flow equal to the fitted slope.

        Args:
            dates: The future days to project.

        Returns:
            An array of identical daily flows.
        """
        return np.full(len(dates), self.slope_, dtype=float)


class RecurringAwareForecaster(Forecaster):
    """Replay known standing orders and add an irregular-spending baseline.

    Recurring payments are detected with a
    :class:`~fintrack.recurring.RecurringDetector` and booked on the days they
    are actually due. Everything else is smoothed into a constant daily rate,
    which keeps the projection realistic without pretending to know when the
    next trip to the supermarket happens.

    Args:
        starting_balance: Balance before the first transaction.
        detector: Detector used to find the standing orders. Defaults to a
            :class:`~fintrack.recurring.RecurringDetector` with its standard
            thresholds.
        baseline_window: Number of trailing days used to average the
            irregular spending.
    """

    def __init__(
        self,
        starting_balance: float = 0.0,
        detector: RecurringDetector | None = None,
        baseline_window: int = 180,
    ) -> None:
        super().__init__(starting_balance)
        self.detector = detector or RecurringDetector()
        self.baseline_window = baseline_window
        self.payments_: list = []
        self.daily_baseline_: float = 0.0

    def fit(self, frame: pd.DataFrame) -> RecurringAwareForecaster:
        """Detect standing orders and measure the irregular baseline.

        Args:
            frame: A transaction frame.

        Returns:
            ``self``.
        """
        super().fit(frame)
        self.payments_ = self.detector.detect(frame)
        recurring_merchants = {p.merchant for p in self.payments_}

        irregular = frame.loc[~frame["merchant"].isin(recurring_merchants)]
        cutoff = self.last_date - pd.Timedelta(days=self.baseline_window)
        recent = irregular.loc[irregular["date"] > cutoff]
        if recent.empty:
            self.daily_baseline_ = 0.0
        else:
            span = max((self.last_date - cutoff).days, 1)
            self.daily_baseline_ = float(recent["amount"].sum() / span)
        return self

    def _projected_flows(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """Return the baseline plus every standing order due on each date.

        Args:
            dates: The future days to project.

        Returns:
            One signed flow per date.
        """
        flows = np.full(len(dates), self.daily_baseline_, dtype=float)
        first = dates[0]
        for payment in self.payments_:
            due = pd.Timestamp(payment.last_seen) + pd.Timedelta(days=payment.cadence.days)
            while due < first:
                due += pd.Timedelta(days=payment.cadence.days)
            while due <= dates[-1]:
                flows[(due - first).days] += payment.mean_amount
                due += pd.Timedelta(days=payment.cadence.days)
        return flows

    def upcoming(self, days: int = 30) -> pd.DataFrame:
        """List the standing orders falling due in the next ``days`` days.

        Args:
            days: Size of the look-ahead window.

        Returns:
            A frame with ``date``, ``merchant``, ``category`` and ``amount``,
            sorted by date.

        Raises:
            RuntimeError: If the forecaster has not been fitted.
        """
        first = self.last_date + pd.Timedelta(days=1)
        horizon = self.last_date + pd.Timedelta(days=days)
        rows = []
        for payment in self.payments_:
            due = pd.Timestamp(payment.last_seen) + pd.Timedelta(days=payment.cadence.days)
            while due < first:
                due += pd.Timedelta(days=payment.cadence.days)
            while due <= horizon:
                rows.append(
                    {
                        "date": due,
                        "merchant": payment.merchant,
                        "category": payment.category.value,
                        "amount": payment.mean_amount,
                    }
                )
                due += pd.Timedelta(days=payment.cadence.days)
        columns = ["date", "merchant", "category", "amount"]
        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(rows, columns=columns).sort_values("date").reset_index(drop=True)
