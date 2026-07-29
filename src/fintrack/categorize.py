"""Assigning a :class:`~fintrack.models.Category` to each transaction.

Categorisation is expressed as a small class hierarchy so that a caller can
swap in their own strategy:

* :class:`Categorizer` -- the abstract interface plus the shared frame logic
  and the sign-based fallback.
* :class:`KeywordCategorizer` -- matches lowercase substrings, easy to extend.
* :class:`RegexCategorizer` -- matches regular expressions, for finer control.

Both concrete classes ship with sensible defaults, so most users only need
:func:`default_categorizer`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping

import pandas as pd

from .models import Category

__all__ = [
    "DEFAULT_KEYWORDS",
    "Categorizer",
    "KeywordCategorizer",
    "RegexCategorizer",
    "default_categorizer",
]

#: Substrings that identify each category, checked in order of specificity.
DEFAULT_KEYWORDS: Mapping[Category, tuple[str, ...]] = {
    Category.INCOME: ("salary", "gehalt", "lohn", "erstattung", "refund", "weihnachtsgeld"),
    Category.HOUSING: ("miete", "rent", "hausgeld", "nebenkosten", "hypothek"),
    Category.UTILITIES: (
        "stadtwerke",
        "strom",
        "gas",
        "wasser",
        "vodafone",
        "telekom",
        "internet",
        "mobilfunk",
        "o2",
        "dsl",
    ),
    Category.SUBSCRIPTIONS: (
        "spotify",
        "netflix",
        "dropbox",
        "adobe",
        "prime",
        "disney",
        "abo",
        "fitness",
        "mcfit",
        "bahncard",
    ),
    Category.GROCERIES: (
        "rewe",
        "edeka",
        "aldi",
        "lidl",
        "penny",
        "kaufland",
        "netto",
        "dm drogerie",
        "rossmann",
        "supermarkt",
    ),
    Category.DINING: (
        "backwerk",
        "cafe",
        "pizzeria",
        "sushi",
        "burger",
        "restaurant",
        "imbiss",
        "mcdonald",
        "starbucks",
        "lieferando",
    ),
    Category.TRANSPORT: (
        "bvg",
        "deutsche bahn",
        "db vertrieb",
        "tankstelle",
        "aral",
        "shell",
        "uber",
        "taxi",
        "parkhaus",
        "flug",
        "lufthansa",
        "ryanair",
        "hotel",
    ),
    Category.HEALTH: (
        "apotheke",
        "zahnarzt",
        "arzt",
        "optiker",
        "fielmann",
        "krankenkasse",
        "klinik",
    ),
    Category.ENTERTAINMENT: (
        "kino",
        "cinestar",
        "steam",
        "ticketmaster",
        "konzert",
        "bar ",
        "museum",
        "theater",
    ),
    Category.SHOPPING: (
        "amazon",
        "zalando",
        "media markt",
        "ikea",
        "saturn",
        "apple store",
        "otto",
        "bosch",
    ),
    Category.SAVINGS: ("sparplan", "etf", "depot", "tagesgeld", "festgeld", "versicherung"),
}


class Categorizer(ABC):
    """Base class for every categorisation strategy.

    Subclasses only implement :meth:`match`. The shared :meth:`categorize` and
    :meth:`apply` methods handle the fallback rules and the pandas plumbing.
    """

    #: Category used when a rule matched nothing and the amount is negative.
    fallback: Category = Category.OTHER

    @abstractmethod
    def match(self, description: str) -> Category | None:
        """Return the category a description matches, if any.

        Args:
            description: Raw description text from the statement.

        Returns:
            The matched category, or ``None`` when no rule applies.
        """

    def categorize(self, description: str, amount: float = -1.0) -> Category:
        """Categorise a single transaction, always returning a category.

        Money coming in that no rule claims is treated as income; money going
        out falls back to :attr:`fallback`.

        Args:
            description: Raw description text.
            amount: Signed amount, used only for the fallback decision.

        Returns:
            The resolved category.
        """
        matched = self.match(description)
        if matched is not None:
            return matched
        return Category.INCOME if amount > 0 else self.fallback

    def apply(self, frame: pd.DataFrame, overwrite: bool = False) -> pd.DataFrame:
        """Add a ``category`` column to a transaction frame.

        Args:
            frame: A frame as returned by
                :func:`~fintrack.loader.load_transactions`.
            overwrite: Re-categorise rows that already carry a category.

        Returns:
            A copy of ``frame`` with a populated ``category`` column.
        """
        out = frame.copy()
        if "category" in out.columns and not overwrite:
            todo = out["category"].isna()
        else:
            out["category"] = pd.Series(pd.NA, index=out.index, dtype="string")
            todo = pd.Series(True, index=out.index)

        if todo.any():
            out.loc[todo, "category"] = [
                self.categorize(description, amount).value
                for description, amount in zip(
                    out.loc[todo, "description"], out.loc[todo, "amount"], strict=True
                )
            ]
        out["category"] = out["category"].astype("string")
        return out

    def __repr__(self) -> str:
        """Return a debug representation naming the concrete strategy."""
        return f"{type(self).__name__}(rules={len(self)})"

    @abstractmethod
    def __len__(self) -> int:
        """Return how many categories this categorizer has rules for."""


class KeywordCategorizer(Categorizer):
    """Categorise by looking for lowercase substrings in the description.

    Args:
        keywords: Mapping of category to the substrings that identify it.
            Defaults to :data:`DEFAULT_KEYWORDS`.
        fallback: Category assigned to unmatched outgoing transactions.
    """

    def __init__(
        self,
        keywords: Mapping[Category, Iterable[str]] | None = None,
        fallback: Category = Category.OTHER,
    ) -> None:
        source = DEFAULT_KEYWORDS if keywords is None else keywords
        self.keywords: dict[Category, tuple[str, ...]] = {
            category: tuple(word.lower() for word in words) for category, words in source.items()
        }
        self.fallback = fallback

    def match(self, description: str) -> Category | None:
        """Return the first category whose keywords appear in the description.

        Args:
            description: Raw description text.

        Returns:
            The matched category, or ``None``.
        """
        text = str(description).lower()
        for category, words in self.keywords.items():
            if any(word in text for word in words):
                return category
        return None

    def add(self, category: Category, *words: str) -> KeywordCategorizer:
        """Register extra keywords for a category.

        Args:
            category: The category to extend.
            *words: Substrings to add.

        Returns:
            ``self``, so calls can be chained.
        """
        existing = self.keywords.get(category, ())
        self.keywords[category] = existing + tuple(word.lower() for word in words)
        return self

    def __len__(self) -> int:
        """Return the number of categories with at least one keyword."""
        return len(self.keywords)


class RegexCategorizer(Categorizer):
    r"""Categorise using regular expressions instead of plain substrings.

    Useful when a keyword would be too greedy, for example ``\bbar\b``
    matching the pub but not "Barbershop".

    Args:
        patterns: Mapping of category to regular expression strings.
        fallback: Category assigned to unmatched outgoing transactions.
    """

    def __init__(
        self,
        patterns: Mapping[Category, str],
        fallback: Category = Category.OTHER,
    ) -> None:
        self.patterns: dict[Category, re.Pattern[str]] = {
            category: re.compile(pattern, re.IGNORECASE) for category, pattern in patterns.items()
        }
        self.fallback = fallback

    @classmethod
    def from_keywords(
        cls,
        keywords: Mapping[Category, Iterable[str]] | None = None,
        fallback: Category = Category.OTHER,
    ) -> RegexCategorizer:
        """Build word-boundary patterns from a keyword mapping.

        Args:
            keywords: Mapping of category to substrings. Defaults to
                :data:`DEFAULT_KEYWORDS`.
            fallback: Category assigned to unmatched outgoing transactions.

        Returns:
            A categorizer matching each keyword on word boundaries.
        """
        source = DEFAULT_KEYWORDS if keywords is None else keywords
        patterns = {
            category: "|".join(rf"\b{re.escape(word.strip())}\b" for word in words)
            for category, words in source.items()
        }
        return cls(patterns, fallback=fallback)

    def match(self, description: str) -> Category | None:
        """Return the first category whose pattern matches the description.

        Args:
            description: Raw description text.

        Returns:
            The matched category, or ``None``.
        """
        text = str(description)
        for category, pattern in self.patterns.items():
            if pattern.search(text):
                return category
        return None

    def __len__(self) -> int:
        """Return the number of categories with a pattern."""
        return len(self.patterns)


def default_categorizer() -> KeywordCategorizer:
    """Return the categorizer used by the command line interface.

    Returns:
        A :class:`KeywordCategorizer` loaded with :data:`DEFAULT_KEYWORDS`.
    """
    return KeywordCategorizer()
