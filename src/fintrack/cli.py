"""Command line interface for fintrack.

Run ``python -m fintrack --help`` (or ``fintrack --help`` once installed) for
the list of subcommands. Every subcommand reads the same transaction CSV and
prints a plain-text report; ``plot`` additionally writes PNG files.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import __version__
from .advisor import Advisor
from .analysis import category_summary, monthly_summary, overall_stats, top_merchants
from .categorize import default_categorizer
from .forecast import LinearForecaster, RecurringAwareForecaster
from .loader import TransactionDataError, load_transactions, sample_data_path
from .recurring import RecurringDetector, recurring_to_frame

__all__ = ["build_parser", "main"]

_RULE = "-" * 72


def _heading(text: str) -> str:
    """Format a section heading.

    Args:
        text: The heading text.

    Returns:
        The heading followed by a horizontal rule.
    """
    return f"\n{text}\n{_RULE}"


def _load(args: argparse.Namespace) -> pd.DataFrame:
    """Load and categorise the transaction file selected on the command line.

    Args:
        args: Parsed command line arguments.

    Returns:
        A categorised transaction frame.
    """
    return default_categorizer().apply(load_transactions(args.input))


def cmd_summary(args: argparse.Namespace) -> int:
    """Print headline figures, the category breakdown and the top merchants.

    Args:
        args: Parsed command line arguments.

    Returns:
        Process exit code.
    """
    frame = _load(args)
    stats = overall_stats(frame)
    first, last = frame["date"].min().date(), frame["date"].max().date()

    print(_heading(f"Overview  {first} to {last}"))
    print(f"transactions      {int(stats['transactions']):>12,}")
    print(f"total income      {stats['income']:>12,.2f}")
    print(f"total expenses    {stats['expenses']:>12,.2f}")
    print(f"net result        {stats['net']:>12,.2f}")
    print(f"monthly income    {stats['monthly_income']:>12,.2f}")
    print(f"monthly expenses  {stats['monthly_expenses']:>12,.2f}")
    print(f"monthly net       {stats['monthly_net']:>12,.2f}")
    print(f"savings rate      {stats['savings_rate']:>11.1%}")

    print(_heading("Spending by category"))
    summary = category_summary(frame)
    print(f"{'category':<16}{'total':>12}{'per month':>12}{'share':>8}{'count':>8}")
    for name, row in summary.iterrows():
        print(
            f"{str(name):<16}{row['total']:>12,.2f}{row['monthly']:>12,.2f}"
            f"{row['share']:>8.1%}{int(row['count']):>8}"
        )

    print(_heading(f"Top {args.top} merchants"))
    for name, row in top_merchants(frame, args.top).iterrows():
        print(f"{str(name):<32}{row['total']:>12,.2f}{int(row['count']):>6}  {row['category']}")

    if args.monthly:
        print(_heading("Monthly cash flow"))
        monthly = monthly_summary(frame)
        print(f"{'month':<10}{'income':>12}{'expenses':>12}{'net':>12}")
        for month, row in monthly.iterrows():
            print(
                f"{month:%Y-%m}   {row['income']:>12,.2f}{row['expenses']:>12,.2f}"
                f"{row['net']:>12,.2f}"
            )
    return 0


def cmd_recurring(args: argparse.Namespace) -> int:
    """Print every detected recurring payment.

    Args:
        args: Parsed command line arguments.

    Returns:
        Process exit code.
    """
    frame = _load(args)
    detector = RecurringDetector(
        min_occurrences=args.min_occurrences,
        include_income=not args.expenses_only,
    )
    payments = detector.detect(frame)

    print(_heading(f"Recurring payments  ({detector.min_occurrences}+ occurrences)"))
    if not payments:
        print("None detected.")
        return 0
    print(f"{'merchant':<28}  {'cadence':<9}  {'amount':>9}  {'n':<4} {'per year':>11}  category")
    for payment in payments:
        print(payment)
    print(f"\nCombined monthly commitment: {detector.monthly_commitment(payments):,.2f}")

    if args.csv:
        recurring_to_frame(payments).to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}")
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    """Project the balance forward and list the upcoming standing orders.

    Args:
        args: Parsed command line arguments.

    Returns:
        Process exit code.
    """
    frame = _load(args)
    model: RecurringAwareForecaster | LinearForecaster
    if args.model == "linear":
        model = LinearForecaster(args.balance).fit(frame)
    else:
        model = RecurringAwareForecaster(args.balance).fit(frame)
    projection = model.predict(args.days)

    print(_heading(f"Balance forecast  ({args.model}, {args.days} days)"))
    print(f"balance on {model.last_date.date()}   {model.last_balance:>12,.2f}")
    print(f"average monthly net        {model.monthly_net():>12,.2f}")
    print(f"projected {projection.index[-1].date()}  {projection.iloc[-1]:>12,.2f}")
    low, low_date = projection.min(), projection.idxmin().date()
    print(f"lowest point               {low:>12,.2f}  on {low_date}")
    if (projection < 0).any():
        first_negative = projection[projection < 0].index[0].date()
        print(f"WARNING: balance turns negative on {first_negative}")

    print(_heading("Projected month ends"))
    for month, value in projection.resample("ME").last().items():
        print(f"{month:%Y-%m}   {value:>12,.2f}")

    if isinstance(model, RecurringAwareForecaster):
        upcoming = model.upcoming(min(args.days, 31))
        if not upcoming.empty:
            print(_heading(f"Standing orders due in the next {min(args.days, 31)} days"))
            for row in upcoming.itertuples(index=False):
                print(
                    f"{row.date:%Y-%m-%d}  {row.merchant:<28}{row.amount:>11,.2f}  {row.category}"
                )
    return 0


def cmd_advise(args: argparse.Namespace) -> int:
    """Print savings recommendations.

    Args:
        args: Parsed command line arguments.

    Returns:
        Process exit code.
    """
    frame = _load(args)
    advisor = Advisor(target_savings_rate=args.target_rate)
    print(_heading("Recommendations"))
    print(advisor.format_report(advisor.advise(frame)))
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    """Render the charts to PNG files, optionally showing them.

    Args:
        args: Parsed command line arguments.

    Returns:
        Process exit code.
    """
    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotting import save_all

    frame = _load(args)
    written = save_all(frame, args.outdir, days=args.days, starting_balance=args.balance)
    print(_heading("Charts"))
    for path in written:
        print(f"wrote {path}")

    if args.show:
        for path in written:
            plt.figure()
            plt.imshow(plt.imread(path))
            plt.axis("off")
        plt.show()
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Run the summary, recurring, forecast and advice reports in one go.

    Args:
        args: Parsed command line arguments.

    Returns:
        Process exit code.
    """
    for command in (cmd_summary, cmd_recurring, cmd_forecast, cmd_advise):
        command(args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the command line interface.

    Returns:
        A parser whose ``func`` default on each subparser runs that command.
    """
    parser = argparse.ArgumentParser(
        prog="fintrack",
        description="Analyse a CSV of bank transactions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"fintrack {__version__}")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help=f"transaction CSV to analyse (default: bundled sample, {sample_data_path().name})",
    )
    common.add_argument(
        "-b",
        "--balance",
        type=float,
        default=0.0,
        help="account balance before the first transaction",
    )

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    summary = subparsers.add_parser(
        "summary", parents=[common], help="headline figures and category breakdown"
    )
    summary.add_argument("--top", type=int, default=10, help="how many merchants to rank")
    summary.add_argument("--monthly", action="store_true", help="also print the monthly cash flow")
    summary.set_defaults(func=cmd_summary)

    recurring = subparsers.add_parser(
        "recurring", parents=[common], help="detect subscriptions and standing orders"
    )
    recurring.add_argument(
        "--min-occurrences", type=int, default=3, help="minimum number of occurrences"
    )
    recurring.add_argument(
        "--expenses-only", action="store_true", help="hide recurring income such as salary"
    )
    recurring.add_argument("--csv", type=Path, default=None, help="also write the table to a CSV")
    recurring.set_defaults(func=cmd_recurring)

    forecast = subparsers.add_parser(
        "forecast", parents=[common], help="project the balance forward"
    )
    forecast.add_argument("--days", type=int, default=90, help="forecast horizon in days")
    forecast.add_argument(
        "--model",
        choices=("recurring", "linear"),
        default="recurring",
        help="forecasting strategy",
    )
    forecast.set_defaults(func=cmd_forecast)

    advise = subparsers.add_parser("advise", parents=[common], help="textual savings advice")
    advise.add_argument(
        "--target-rate", type=float, default=0.20, help="savings rate you are aiming for"
    )
    advise.set_defaults(func=cmd_advise)

    plot = subparsers.add_parser("plot", parents=[common], help="render charts as PNG files")
    plot.add_argument("--outdir", type=Path, default=Path("plots"), help="output directory")
    plot.add_argument("--days", type=int, default=180, help="forecast horizon in days")
    plot.add_argument("--show", action="store_true", help="open the charts in a window")
    plot.set_defaults(func=cmd_plot)

    report = subparsers.add_parser(
        "report", parents=[common], help="run every text report in sequence"
    )
    report.add_argument("--top", type=int, default=5, help="how many merchants to rank")
    report.add_argument("--monthly", action="store_true", help="also print the monthly cash flow")
    report.add_argument("--days", type=int, default=90, help="forecast horizon in days")
    report.set_defaults(
        func=cmd_report,
        min_occurrences=3,
        expenses_only=False,
        csv=None,
        model="recurring",
        target_rate=0.20,
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m fintrack`` and the ``fintrack`` script.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` on success, ``1`` on a data or file error.
    """
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, TransactionDataError) as error:
        print(f"fintrack: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
