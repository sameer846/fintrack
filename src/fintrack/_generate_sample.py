"""Generator for the synthetic dataset shipped with the package.

This module is a development utility, not part of the public API. It produces
``data/sample_transactions.csv`` deterministically, so re-running it never
creates a spurious diff::

    uv run python -m fintrack._generate_sample
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START = "2023-01-01"
END = "2024-12-31"
SEED = 20240117

#: Regular payments: (description, cadence in days, day-of-month anchor, mean, spread).
_RECURRING: list[tuple[str, int, int, float, float]] = [
    ("SALARY ACME GMBH", 30, 28, 3450.00, 0.0),
    ("MIETE WOHNUNG BERLIN", 30, 1, -1180.00, 0.0),
    ("STADTWERKE STROM", 30, 5, -78.50, 4.0),
    ("INTERNET VODAFONE DSL", 30, 7, -39.99, 0.0),
    ("MOBILFUNK O2 CARD PAYMENT 88213", 30, 12, -24.99, 0.0),
    ("SPOTIFY AB CARD PAYMENT 4471", 30, 9, -10.99, 0.0),
    ("NETFLIX INTERNATIONAL", 30, 17, -17.99, 0.0),
    ("FITNESSSTUDIO MCFIT DIRECT DEBIT", 30, 3, -29.90, 0.0),
    ("CLOUD STORAGE DROPBOX", 30, 22, -11.99, 0.0),
    ("ADOBE CREATIVE CLOUD", 30, 25, -23.99, 0.0),
    ("BAHNCARD 25 DEUTSCHE BAHN", 365, 14, -59.90, 0.0),
    ("KFZ VERSICHERUNG ALLIANZ", 91, 20, -142.00, 0.0),
    ("SPARPLAN ETF WORLD", 30, 2, -300.00, 0.0),
    ("KRANKENKASSE TK BEITRAG", 30, 15, -211.00, 0.0),
]

#: Irregular spending: (description pool, transactions per month, mean, spread).
_IRREGULAR: list[tuple[tuple[str, ...], float, float, float]] = [
    (
        ("REWE MARKT", "EDEKA SUEDWEST", "ALDI SUED", "LIDL FILIALE", "DM DROGERIE"),
        9.0,
        -41.0,
        16.0,
    ),
    (
        ("BACKWERK", "CAFE LUISE", "PIZZERIA DA MARIO", "SUSHI PALACE", "BURGER LAB"),
        6.0,
        -19.5,
        9.0,
    ),
    (("BVG TICKET", "DB VERTRIEB GMBH", "TANKSTELLE ARAL", "UBER TRIP"), 3.5, -27.0, 14.0),
    (("AMAZON MARKETPLACE", "ZALANDO SE", "MEDIA MARKT", "IKEA DEUTSCHLAND"), 2.5, -68.0, 45.0),
    (("KINO CINESTAR", "STEAM GAMES", "KONZERT TICKETMASTER", "BAR NACHTEULE"), 2.0, -31.0, 18.0),
    (("APOTHEKE AM PLATZ", "ZAHNARZT PRAXIS", "OPTIKER FIELMANN"), 0.6, -46.0, 30.0),
]

#: One-off events: (description, ISO date, amount).
_ONE_OFFS: list[tuple[str, str, float]] = [
    ("URLAUB FLUG LUFTHANSA", "2023-06-14", -612.40),
    ("HOTEL LISSABON", "2023-06-16", -486.00),
    ("STEUERERSTATTUNG FINANZAMT", "2023-08-03", 1284.55),
    ("WASCHMASCHINE BOSCH", "2023-11-21", -549.00),
    ("URLAUB FLUG RYANAIR", "2024-05-08", -288.10),
    ("HOTEL BARCELONA", "2024-05-10", -534.00),
    ("STEUERERSTATTUNG FINANZAMT", "2024-08-06", 971.20),
    ("WEIHNACHTSGELD ACME GMBH", "2024-11-29", 1600.00),
    ("LAPTOP APPLE STORE", "2024-09-12", -1449.00),
]


def _recurring_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    """Generate rows for every regular payment across the whole period.

    Args:
        rng: Seeded random generator used for the amount jitter.

    Returns:
        A list of ``{"date", "description", "amount"}`` mappings.
    """
    start, end = pd.Timestamp(START), pd.Timestamp(END)
    rows: list[dict[str, object]] = []
    for description, period, anchor, mean, spread in _RECURRING:
        if period >= 365:
            dates = pd.date_range(start, end, freq="YS") + pd.Timedelta(days=anchor - 1)
        elif period >= 91:
            dates = pd.date_range(start, end, freq="QS") + pd.Timedelta(days=anchor - 1)
        else:
            dates = pd.date_range(start, end, freq="MS") + pd.Timedelta(days=anchor - 1)
        # Real debits slip a day or two around weekends and holidays.
        jitter = rng.integers(-1, 2, size=len(dates))
        for offset, when in zip(jitter, dates, strict=True):
            day = when + pd.Timedelta(days=int(offset))
            if not start <= day <= end:
                continue
            amount = mean if spread == 0 else mean + rng.normal(0.0, spread)
            rows.append(
                {"date": day, "description": description, "amount": round(float(amount), 2)}
            )
    return rows


def _irregular_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    """Generate rows for the noisy day-to-day spending.

    Args:
        rng: Seeded random generator.

    Returns:
        A list of ``{"date", "description", "amount"}`` mappings.
    """
    start, end = pd.Timestamp(START), pd.Timestamp(END)
    months = pd.date_range(start, end, freq="MS")
    rows: list[dict[str, object]] = []
    for pool, per_month, mean, spread in _IRREGULAR:
        for month in months:
            count = int(rng.poisson(per_month))
            span = (month + pd.offsets.MonthEnd(0) - month).days + 1
            for _ in range(count):
                day = month + pd.Timedelta(days=int(rng.integers(0, span)))
                if not start <= day <= end:
                    continue
                amount = min(-1.0, mean + rng.normal(0.0, spread))
                rows.append(
                    {
                        "date": day,
                        "description": str(rng.choice(pool)),
                        "amount": round(float(amount), 2),
                    }
                )
    return rows


def generate(seed: int = SEED) -> pd.DataFrame:
    """Build the full synthetic statement.

    Args:
        seed: Seed for the random generator; the default reproduces the CSV
            committed to the repository.

    Returns:
        A frame with ``date``, ``description`` and ``amount`` columns sorted by
        date.
    """
    rng = np.random.default_rng(seed)
    rows = _recurring_rows(rng) + _irregular_rows(rng)
    rows += [
        {"date": pd.Timestamp(when), "description": description, "amount": amount}
        for description, when, amount in _ONE_OFFS
    ]
    frame = pd.DataFrame(rows).sort_values(["date", "description"]).reset_index(drop=True)
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    return frame


def main() -> None:
    """Write the generated dataset to ``fintrack/data/sample_transactions.csv``."""
    target = Path(__file__).parent / "data" / "sample_transactions.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = generate()
    frame.to_csv(target, index=False)
    print(f"Wrote {len(frame)} transactions to {target}")


if __name__ == "__main__":
    main()
