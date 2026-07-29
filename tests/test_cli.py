"""End-to-end tests for the command line interface and the plots."""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

import fintrack  # noqa: E402
from fintrack.cli import build_parser, main  # noqa: E402
from fintrack.plotting import (  # noqa: E402
    plot_balance_forecast,
    plot_category_spending,
    plot_monthly_cashflow,
    save_all,
)

COMMANDS = ["summary", "recurring", "forecast", "advise", "report"]


@pytest.mark.parametrize("command", COMMANDS)
def test_every_text_command_succeeds_on_the_bundled_data(command, capsys):
    assert main([command, "--balance", "2500"]) == 0
    assert capsys.readouterr().out.strip()


def test_summary_reports_the_headline_numbers(capsys):
    main(["summary", "--monthly", "--top", "3"])
    out = capsys.readouterr().out
    assert "savings rate" in out
    assert "Spending by category" in out
    assert "Top 3 merchants" in out
    assert "Monthly cash flow" in out


def test_forecast_horizon_is_honoured(capsys):
    main(["forecast", "--days", "45", "--model", "linear"])
    assert "linear, 45 days" in capsys.readouterr().out


def test_recurring_can_write_a_csv(tmp_path, capsys):
    target = tmp_path / "recurring.csv"
    assert main(["recurring", "--csv", str(target)]) == 0
    assert target.is_file()
    assert "merchant" in target.read_text(encoding="utf-8")


def test_a_missing_file_exits_with_an_error(capsys):
    assert main(["summary", "--input", "nope.csv"]) == 1
    assert "fintrack:" in capsys.readouterr().err


def test_an_unknown_command_is_rejected():
    with pytest.raises(SystemExit):
        main(["nonsense"])


def test_parser_exposes_all_documented_subcommands():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--version"])
    for command in [*COMMANDS, "plot"]:
        assert parser.parse_args([command]).func is not None


def test_plot_command_writes_three_pngs(tmp_path, capsys):
    assert main(["plot", "--outdir", str(tmp_path), "--days", "30"]) == 0
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "cashflow.png",
        "categories.png",
        "forecast.png",
    ]


@pytest.mark.parametrize(
    "plot", [plot_category_spending, plot_monthly_cashflow, plot_balance_forecast]
)
def test_plots_draw_onto_a_supplied_axes(plot, sample):
    figure, ax = plt.subplots()
    assert plot(sample, ax=ax) is ax
    assert ax.get_title(loc="left")
    plt.close(figure)


def test_save_all_creates_the_directory(tmp_path, sample):
    target = tmp_path / "nested" / "plots"
    written = save_all(sample, target, days=30)
    assert len(written) == 3
    assert all(p.is_file() for p in written)


def test_public_api_is_importable_from_the_top_level():
    for name in fintrack.__all__:
        assert hasattr(fintrack, name), name
    assert fintrack.__version__ == "0.1.0"
