"""Reading transaction CSV files into a validated pandas frame.

A transaction CSV needs three columns -- ``date``, ``description`` and
``amount`` -- and may optionally carry a ``category`` column if the records
have already been classified. Everything downstream in ``fintrack`` operates on
the frame produced by :func:`load_transactions`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

import pandas as pd

from .models import Category, Transaction

__all__ = [
    "REQUIRED_COLUMNS",
    "TransactionDataError",
    "frame_to_transactions",
    "load_transactions",
    "normalise_merchant",
    "sample_data_path",
    "transactions_to_frame",
]

#: Columns every transaction file must provide.
REQUIRED_COLUMNS: tuple[str, ...] = ("date", "description", "amount")

#: Noise that banks append to descriptions and that says nothing about the merchant.
_NOISE_PATTERN = re.compile(
    r"""
    \b(?:
        card\s*payment | direct\s*debit | standing\s*order | sepa | pos | ref
        | transaction | purchase | payment | debit | credit | online | contactless
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

#: Trailing reference numbers, dates and store ids.
_TOKEN_NOISE = re.compile(r"[#*]?\b(?:\d{2,}|[a-z]*\d{3,}[a-z\d]*)\b", re.IGNORECASE)


class TransactionDataError(ValueError):
    """Raised when a transaction file is missing columns or holds bad values."""


def sample_data_path() -> Path:
    """Return the path to the sample dataset shipped inside the package.

    Returns:
        Filesystem path to ``sample_transactions.csv``.
    """
    return Path(str(resources.files("fintrack") / "data" / "sample_transactions.csv"))


def normalise_merchant(description: str) -> str:
    """Reduce a raw bank description to a stable merchant key.

    Strips payment-method boilerplate, reference numbers and punctuation so
    that ``"CARD PAYMENT SPOTIFY AB 4471"`` and ``"Spotify AB"`` collapse onto
    the same key.

    Args:
        description: The raw description text from the statement.

    Returns:
        A lowercase merchant key, or ``"unknown"`` if nothing survives.
    """
    text = _NOISE_PATTERN.sub(" ", str(description).lower())
    text = _TOKEN_NOISE.sub(" ", text)
    text = re.sub(r"[^a-z\s]+", " ", text)
    tokens = [t for t in text.split() if len(t) > 1]
    return " ".join(tokens[:3]) if tokens else "unknown"


def load_transactions(path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate a transaction CSV file.

    Args:
        path: Path to the CSV file. Defaults to the bundled sample dataset.

    Returns:
        A frame sorted by date with the columns ``date`` (datetime),
        ``description``, ``merchant``, ``amount`` (float) and, when the file
        supplied one, ``category``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        TransactionDataError: If required columns are missing or the ``date``
            and ``amount`` columns cannot be parsed.
    """
    csv_path = Path(path) if path is not None else sample_data_path()
    if not csv_path.is_file():
        raise FileNotFoundError(f"No transaction file at {csv_path}")

    frame = pd.read_csv(csv_path)
    frame.columns = [str(c).strip().lower() for c in frame.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise TransactionDataError(
            f"{csv_path} is missing required column(s): {', '.join(missing)}"
        )

    return _clean(frame, source=csv_path)


def _clean(frame: pd.DataFrame, source: Path | str = "<frame>") -> pd.DataFrame:
    """Coerce types, drop unusable rows and sort a raw transaction frame.

    Args:
        frame: Raw frame with at least the required columns.
        source: Label used in error messages.

    Returns:
        A cleaned copy with a fresh integer index.

    Raises:
        TransactionDataError: If no row survives parsing.
    """
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce", format="mixed")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    out["description"] = out["description"].astype("string").fillna("").str.strip()

    usable = out["date"].notna() & out["amount"].notna()
    if not usable.any():
        raise TransactionDataError(f"{source} contains no rows with a valid date and amount")
    out = out.loc[usable]

    if "category" in out.columns:
        out["category"] = out["category"].astype("string").str.strip().str.lower()
        known = {c.value for c in Category}
        out["category"] = out["category"].where(out["category"].isin(known), Category.OTHER.value)

    out["merchant"] = out["description"].map(normalise_merchant)

    columns = ["date", "description", "merchant", "amount"]
    if "category" in out.columns:
        columns.append("category")
    return out[columns].sort_values("date").reset_index(drop=True)


def transactions_to_frame(transactions: Iterable[Transaction]) -> pd.DataFrame:
    """Build a transaction frame from :class:`~fintrack.models.Transaction` objects.

    Args:
        transactions: The records to convert.

    Returns:
        A frame in the same shape :func:`load_transactions` returns.

    Raises:
        TransactionDataError: If ``transactions`` is empty.
    """
    rows = [
        {
            "date": t.date,
            "description": t.description,
            "amount": t.amount,
            "category": (t.category or Category.OTHER).value,
        }
        for t in transactions
    ]
    if not rows:
        raise TransactionDataError("Cannot build a transaction frame from an empty sequence")
    return _clean(pd.DataFrame(rows))


def frame_to_transactions(frame: pd.DataFrame) -> list[Transaction]:
    """Convert a transaction frame back into :class:`~fintrack.models.Transaction` objects.

    Args:
        frame: A frame as returned by :func:`load_transactions`.

    Returns:
        One :class:`~fintrack.models.Transaction` per row, in frame order.
    """
    has_category = "category" in frame.columns
    return [
        Transaction(
            date=row.date.date(),
            description=str(row.description),
            amount=float(row.amount),
            category=Category(row.category) if has_category else None,
        )
        for row in frame.itertuples(index=False)
    ]
