"""Build and execute ``notebooks/demo.ipynb``.

Keeping the notebook's source in a plain Python file makes it reviewable in
git and lets the stored outputs be regenerated deterministically::

    uv run python notebooks/build_demo.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

MD = "markdown"
CODE = "code"

CELLS: list[tuple[str, str]] = [
    (
        MD,
        "# fintrack in a notebook\n"
        "\n"
        "`fintrack` is a small library for making sense of a bank statement. This notebook\n"
        "walks through the whole public API on the dataset that ships with the package:\n"
        "load, categorise, find the standing orders, forecast the balance, and ask for\n"
        "advice.\n"
        "\n"
        "Everything shown here is also available from the command line -- see\n"
        "`python -m fintrack --help`.",
    ),
    (
        MD,
        "## 1. Loading a statement\n"
        "\n"
        "`load_transactions` validates the CSV, parses the dates, and reduces each raw\n"
        "bank description to a stable merchant key. Called without arguments it reads the\n"
        "bundled sample dataset.",
    ),
    (
        CODE,
        "import matplotlib.pyplot as plt\n"
        "\n"
        "import fintrack\n"
        "from fintrack import plotting\n"
        "\n"
        "raw = fintrack.load_transactions()\n"
        'print(f\'{len(raw)} transactions from {raw["date"].min():%Y-%m-%d} '
        'to {raw["date"].max():%Y-%m-%d}\')\n'
        "raw.head()",
    ),
    (
        MD,
        "Notice the `merchant` column: `normalise_merchant` strips payment-method\n"
        "boilerplate and reference numbers so that the same shop always lands on the same\n"
        "key. That is what makes the recurring detection in section 3 possible.",
    ),
    (
        CODE,
        "for description in ['CARD PAYMENT SPOTIFY AB 4471', 'Spotify AB', "
        "'DIRECT DEBIT FITNESSSTUDIO MCFIT']:\n"
        "    print(f'{description:<36} -> {fintrack.normalise_merchant(description)}')",
    ),
    (
        MD,
        "## 2. Categorising\n"
        "\n"
        "A `Categorizer` turns descriptions into a `Category`. Two implementations ship\n"
        "with the package -- `KeywordCategorizer` and `RegexCategorizer` -- and both are\n"
        "extensible. `apply` adds the `category` column to a whole frame.",
    ),
    (
        CODE,
        "categorizer = fintrack.default_categorizer()\n"
        "frame = categorizer.apply(raw)\n"
        "fintrack.category_summary(frame).round(2)",
    ),
    (
        MD,
        "Adding your own rules is a one-liner. Categorizers are ordinary objects, so you\n"
        "can subclass `Categorizer` if the keyword and regex strategies are not enough.",
    ),
    (
        CODE,
        "custom = fintrack.KeywordCategorizer().add(fintrack.Category.DINING, 'kantine')\n"
        "print(custom.categorize('KANTINE UNI DORTMUND', -4.20))\n"
        "print(custom.categorize('SOMETHING UNKNOWN', -20.0))\n"
        "print(custom.categorize('SOMETHING UNKNOWN', 20.0))",
    ),
    (
        CODE,
        "fig, ax = plt.subplots(figsize=(8, 4))\n"
        "plotting.plot_category_spending(frame, ax=ax)\n"
        "fig.tight_layout()",
    ),
    (
        MD,
        "## 3. Finding the standing orders\n"
        "\n"
        "`RecurringDetector` groups by merchant and keeps a group only when the gaps\n"
        "between occurrences *and* the amounts are both stable. The thresholds are\n"
        "constructor arguments, so you can loosen them for messier data.",
    ),
    (
        CODE,
        "detector = fintrack.RecurringDetector()\n"
        "payments = detector.detect(frame)\n"
        "fintrack.recurring_to_frame(payments)",
    ),
    (
        CODE,
        "subscriptions = [\n"
        "    p for p in payments if p.category is fintrack.Category.SUBSCRIPTIONS\n"
        "]\n"
        "yearly = -sum(p.annual_cost for p in subscriptions)\n"
        "print(f'{len(subscriptions)} subscriptions cost {yearly:,.2f} per year')\n"
        "for payment in subscriptions:\n"
        "    print(payment)",
    ),
    (
        MD,
        "## 4. Forecasting the balance\n"
        "\n"
        "Both forecasters share the same interface, so they are interchangeable. The\n"
        "linear model extrapolates a trend line; the recurring-aware model replays the\n"
        "standing orders on their real due dates and smooths the rest into a daily\n"
        "baseline, which reproduces the monthly saw-tooth.",
    ),
    (
        CODE,
        "OPENING_BALANCE = 2500.0\n"
        "\n"
        "linear = fintrack.LinearForecaster(OPENING_BALANCE).fit(frame)\n"
        "aware = fintrack.RecurringAwareForecaster(OPENING_BALANCE).fit(frame)\n"
        "\n"
        "for model in (linear, aware):\n"
        "    projection = model.predict(180)\n"
        "    print(\n"
        "        f'{type(model).__name__:<26} in 180 days: {projection.iloc[-1]:>12,.2f}'\n"
        "        f'   lowest: {projection.min():>12,.2f}'\n"
        "    )",
    ),
    (
        CODE,
        "aware.upcoming(31)",
    ),
    (
        CODE,
        "fig, ax = plt.subplots(figsize=(9, 4))\n"
        "plotting.plot_balance_forecast(\n"
        "    frame, ax=ax, days=180, starting_balance=OPENING_BALANCE\n"
        ")\n"
        "fig.tight_layout()",
    ),
    (
        MD,
        "## 5. Asking for advice\n"
        "\n"
        "`Advisor` runs seven independent rules and returns `Recommendation` objects\n"
        "ranked by priority and estimated yearly saving. The thresholds it judges against\n"
        "are constructor arguments.",
    ),
    (
        CODE,
        "advisor = fintrack.Advisor()\nprint(advisor.format_report(advisor.advise(frame)))",
    ),
    (
        MD,
        "Tightening the target savings rate changes what the advisor considers acceptable:",
    ),
    (
        CODE,
        "strict = fintrack.Advisor(target_savings_rate=0.35)\n"
        "for recommendation in strict.advise(frame)[:2]:\n"
        "    print(recommendation)\n"
        "    print()",
    ),
    (
        MD,
        "## 6. Composing your own figure\n"
        "\n"
        "Every plotting function takes an optional `ax` and returns it, so the charts can\n"
        "be arranged however you like.",
    ),
    (
        CODE,
        "fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8))\n"
        "plotting.plot_monthly_cashflow(frame, ax=top)\n"
        "plotting.plot_balance_forecast(\n"
        "    frame, ax=bottom, days=120, starting_balance=OPENING_BALANCE\n"
        ")\n"
        "fig.tight_layout()",
    ),
    (
        MD,
        "## 7. Working with individual transactions\n"
        "\n"
        "When a frame is the wrong tool, `frame_to_transactions` hands back ordinary\n"
        "`Transaction` objects -- frozen dataclasses that work with the usual Python\n"
        "toolbox.",
    ),
    (
        CODE,
        "transactions = fintrack.frame_to_transactions(frame)\n"
        "biggest = sorted(transactions, key=lambda t: t.magnitude, reverse=True)[:5]\n"
        "for transaction in biggest:\n"
        "    print(transaction)",
    ),
]


def build() -> nbformat.NotebookNode:
    """Assemble the notebook from :data:`CELLS`.

    Returns:
        An unexecuted notebook node.
    """
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [
        nbformat.v4.new_markdown_cell(source) if kind == MD else nbformat.v4.new_code_cell(source)
        for kind, source in CELLS
    ]
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return notebook


def main() -> None:
    """Build, execute and write ``demo.ipynb`` next to this script."""
    target = Path(__file__).parent / "demo.ipynb"
    notebook = build()
    NotebookClient(notebook, timeout=300, kernel_name="python3").execute(cwd=str(target.parent))
    nbformat.write(notebook, target)
    print(f"Wrote {target} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    main()
