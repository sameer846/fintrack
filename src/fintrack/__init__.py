"""fintrack: analyse personal bank transactions from a CSV file.

The package is built around one pandas frame -- the transaction frame produced
by :func:`~fintrack.loader.load_transactions` -- which every other component
consumes::

    import fintrack

    frame = fintrack.default_categorizer().apply(fintrack.load_transactions())
    payments = fintrack.RecurringDetector().detect(frame)
    balance = fintrack.RecurringAwareForecaster(2500.0).fit(frame).predict(90)
    advice = fintrack.Advisor().advise(frame)

Everything listed in :data:`__all__` is importable straight from the top level.
Plotting lives in :mod:`fintrack.plotting` and is imported separately so that
matplotlib is only loaded when charts are actually needed.
"""

from .advisor import Advisor
from .analysis import (
    category_summary,
    ensure_categorised,
    monthly_summary,
    overall_stats,
    top_merchants,
)
from .categorize import (
    DEFAULT_KEYWORDS,
    Categorizer,
    KeywordCategorizer,
    RegexCategorizer,
    default_categorizer,
)
from .forecast import Forecaster, LinearForecaster, RecurringAwareForecaster, balance_history
from .loader import (
    TransactionDataError,
    frame_to_transactions,
    load_transactions,
    normalise_merchant,
    sample_data_path,
    transactions_to_frame,
)
from .models import Cadence, Category, Recommendation, RecurringPayment, Transaction
from .recurring import RecurringDetector, recurring_to_frame

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_KEYWORDS",
    "Advisor",
    "Cadence",
    "Category",
    "Categorizer",
    "Forecaster",
    "KeywordCategorizer",
    "LinearForecaster",
    "Recommendation",
    "RecurringAwareForecaster",
    "RecurringDetector",
    "RecurringPayment",
    "RegexCategorizer",
    "Transaction",
    "TransactionDataError",
    "__version__",
    "balance_history",
    "category_summary",
    "default_categorizer",
    "ensure_categorised",
    "frame_to_transactions",
    "load_transactions",
    "monthly_summary",
    "normalise_merchant",
    "overall_stats",
    "recurring_to_frame",
    "sample_data_path",
    "top_merchants",
    "transactions_to_frame",
]
