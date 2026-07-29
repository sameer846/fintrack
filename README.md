# fintrack

Point `fintrack` at a CSV of bank transactions and it tells you where your money goes:
it categorises every line, finds the standing orders and subscriptions hiding in the
noise, projects your balance forward, and writes plain-language savings advice.

It works as a command line tool **and** as a library you can import.

```
$ uv run -m fintrack advise

Recommendations
------------------------------------------------------------------------
* Savings rate is 19%, below the 20% target  (up to 470.12/yr)
  You spend 2,937.86 of 3,623.35 income per month. Cutting 39.18 per month would
  reach the target.

* 5 recurring subscriptions cost 1,138.32 per year  (up to 569.16/yr)
  Detected: fitnessstudio mcfit (29.90/monthly), adobe creative cloud (23.99/monthly),
  netflix international (17.99/monthly), cloud storage dropbox (11.99/monthly),
  spotify ab (10.99/monthly). Each one renews silently, so cancelling the ones you no
  longer use is the cheapest saving available.
```

## What it does

| | |
|---|---|
| **Categorise** | Rule-based classification into 12 categories, with keyword and regex strategies you can extend or replace. |
| **Detect recurring payments** | Groups transactions by a normalised merchant key and keeps the groups whose intervals *and* amounts are stable, then labels the cadence (weekly to yearly). |
| **Forecast** | Two interchangeable models: a trend line, and one that replays your standing orders on their real due dates. |
| **Advise** | Seven independent rules covering savings rate, housing share, discretionary spending, subscriptions, dining, spending drift and the emergency buffer. |
| **Visualise** | Matplotlib charts for category spending, monthly cash flow and the balance forecast. |

## Installation

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sameer846/fintrack.git
cd fintrack
uv sync                    # create the venv and install everything
uv pip install -e .        # editable install
```

## Usage

Every subcommand reads the bundled sample dataset unless you pass `--input`, so you can
try it immediately:

```bash
uv run -m fintrack --help
uv run -m fintrack summary --monthly --top 5
uv run -m fintrack recurring --expenses-only
uv run -m fintrack forecast --days 90 --balance 2500
uv run -m fintrack advise --target-rate 0.25
uv run -m fintrack plot --outdir plots --balance 2500
uv run -m fintrack report --balance 2500          # everything at once
```

After `uv pip install -e .` the same commands are available as `fintrack <command>`.

### Subcommands

| Command | What it prints |
|---|---|
| `summary` | Headline figures, spending per category, top merchants, optional monthly table. |
| `recurring` | Every detected standing order with cadence, amount and yearly cost; `--csv` exports it. |
| `forecast` | Projected balance, the low point, month ends, and the payments due in the next 31 days. |
| `advise` | Ranked savings recommendations with estimated yearly savings. |
| `plot` | Writes `categories.png`, `cashflow.png` and `forecast.png`. |
| `report` | Runs `summary`, `recurring`, `forecast` and `advise` in sequence. |

Shared options: `--input/-i` (transaction CSV) and `--balance/-b` (balance before the
first transaction, needed for a meaningful forecast).

### Your own data

The CSV needs three columns — extra columns are ignored, and an optional `category`
column is respected if present:

```csv
date,description,amount
2024-01-05,MIETE WOHNUNG BERLIN,-1180.00
2024-01-06,REWE MARKT,-42.31
2024-01-28,SALARY ACME GMBH,3450.00
```

Amounts are signed: negative is money leaving the account. Dates in any format pandas
recognises; unparseable rows are dropped rather than crashing the run.

```bash
uv run -m fintrack report --input my-statement.csv --balance 1200
```

## Using it as a library

Everything public is re-exported at the top level. The one object the whole package
revolves around is the *transaction frame* returned by `load_transactions`.

```python
import fintrack

frame = fintrack.default_categorizer().apply(
    fintrack.load_transactions("my-statement.csv")
)

# Where does the money go?
print(fintrack.category_summary(frame).round(2))

# What am I paying every month without noticing?
for payment in fintrack.RecurringDetector().detect(frame):
    print(payment)

# What will the balance look like in three months?
model = fintrack.RecurringAwareForecaster(starting_balance=1200.0).fit(frame)
print(model.predict(90).iloc[-1])
print(model.upcoming(30))          # standing orders due in the next 30 days

# What should I change?
advisor = fintrack.Advisor()
print(advisor.format_report(advisor.advise(frame)))
```

Charts live in `fintrack.plotting` (imported separately, so matplotlib only loads when
you need it). Every function takes an optional `ax` and returns it:

```python
import matplotlib.pyplot as plt
from fintrack import plotting

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8))
plotting.plot_monthly_cashflow(frame, ax=top)
plotting.plot_balance_forecast(frame, ax=bottom, days=120, starting_balance=1200.0)
fig.tight_layout()
```

### Extending it

The strategy classes are meant to be subclassed or swapped:

```python
from fintrack import Category, KeywordCategorizer, RecurringDetector

# Add your own merchants
categorizer = KeywordCategorizer().add(Category.DINING, "kantine", "mensa")

# Loosen the thresholds for a messier statement
detector = RecurringDetector(min_occurrences=4, max_amount_variation=0.4)
```

Implement `Categorizer.match` for a completely different classification strategy, or
`Forecaster._projected_flows` for a different projection model — the shared base classes
handle the pandas plumbing either way.

## The sample dataset

`src/fintrack/data/sample_transactions.csv` holds 833 synthetic transactions covering
2023 and 2024: salary, rent, utilities and subscriptions on fixed schedules,
Poisson-distributed everyday spending, and a handful of one-off events such as holidays
and a tax refund. It is generated deterministically by
`src/fintrack/_generate_sample.py`, so `uv run python -m fintrack._generate_sample`
reproduces it byte for byte.

## Example notebook

`notebooks/demo.ipynb` walks through the whole API with rendered charts. Its source
lives in `notebooks/build_demo.py`; regenerate the executed notebook with:

```bash
uv run python notebooks/build_demo.py
```

## Project layout

```
src/fintrack/
    models.py            Transaction, RecurringPayment, Recommendation, Category, Cadence
    loader.py            CSV loading, validation, merchant normalisation
    categorize.py        Categorizer base class + keyword and regex strategies
    recurring.py         RecurringDetector
    forecast.py          Forecaster base class + linear and recurring-aware models
    analysis.py          Shared pandas aggregations
    advisor.py           Rule-based savings advice
    plotting.py          Matplotlib charts
    cli.py               argparse command line interface
    __main__.py          python -m fintrack
    data/                Bundled sample dataset
tests/                   pytest suite
notebooks/               Executable API walkthrough
```

## Development

```bash
uv run pytest                    # 110 tests
uv run ruff check .              # lint
uv run ruff format --check .     # formatting
```

## License

MIT — see [LICENSE](LICENSE).
