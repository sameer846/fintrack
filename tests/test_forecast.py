"""Tests for the balance forecasters."""

from __future__ import annotations

import pandas as pd
import pytest

from conftest import make_frame, monthly_series
from fintrack.forecast import (
    Forecaster,
    LinearForecaster,
    RecurringAwareForecaster,
    balance_history,
)


def steady_frame():
    """Return a frame with a fixed salary in and a fixed rent out every month."""
    return make_frame(
        monthly_series("SALARY ACME GMBH", 2000.0, day=28)
        + monthly_series("MIETE WOHNUNG", -1000.0, day=1)
    )


def test_balance_history_is_daily_and_cumulative():
    history = balance_history(steady_frame(), starting_balance=500.0)
    assert isinstance(history, pd.Series)
    assert history.index.freqstr == "D"
    assert history.iloc[0] == pytest.approx(-500.0)
    assert history.iloc[-1] == pytest.approx(500.0 + 12 * 1000.0)


def test_the_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Forecaster()


def test_using_a_forecaster_before_fitting_is_an_error():
    with pytest.raises(RuntimeError, match="must be fitted"):
        _ = LinearForecaster().last_balance


def test_fit_returns_self_and_flips_the_fitted_flag():
    model = LinearForecaster()
    assert not model.is_fitted
    assert model.fit(steady_frame()) is model
    assert model.is_fitted


def test_linear_forecast_grows_at_the_fitted_slope():
    model = LinearForecaster(starting_balance=0.0).fit(steady_frame())
    assert model.slope_ > 0
    projection = model.predict(30)
    assert len(projection) == 30
    assert projection.iloc[-1] == pytest.approx(model.last_balance + 30 * model.slope_)


def test_forecast_starts_the_day_after_the_history_ends():
    model = LinearForecaster().fit(steady_frame())
    assert model.predict(5).index[0] == model.last_date + pd.Timedelta(days=1)


def test_a_non_positive_horizon_is_rejected():
    model = LinearForecaster().fit(steady_frame())
    with pytest.raises(ValueError, match="days must be positive"):
        model.predict(0)


def test_recurring_forecast_books_standing_orders_on_their_due_dates():
    model = RecurringAwareForecaster(starting_balance=0.0).fit(steady_frame())
    assert {p.merchant for p in model.payments_} == {"salary acme gmbh", "miete wohnung"}

    projection = model.predict(45)
    steps = projection.diff().dropna()
    # Rent and salary land as single-day jumps; every other day is flat.
    jumps = steps[steps.abs() > 500]
    assert len(jumps) >= 2
    assert set(jumps.round(2)) <= {-1000.0, 2000.0}


def test_upcoming_lists_the_next_due_payments():
    model = RecurringAwareForecaster().fit(steady_frame())
    upcoming = model.upcoming(35)
    assert set(upcoming["merchant"]) == {"salary acme gmbh", "miete wohnung"}
    assert upcoming["date"].is_monotonic_increasing
    assert (upcoming["date"] > model.last_date).all()


def test_upcoming_is_empty_when_nothing_recurs():
    frame = make_frame([(f"2024-01-0{d}", "RANDOM SHOP", -10.0 * d) for d in range(1, 5)])
    model = RecurringAwareForecaster().fit(frame)
    assert model.upcoming(30).empty


def test_monthly_net_matches_the_planted_surplus():
    model = LinearForecaster().fit(steady_frame())
    assert model.monthly_net() == pytest.approx(1000.0, rel=0.1)


def test_both_models_broadly_agree_on_the_sample(sample):
    linear = LinearForecaster(2500.0).fit(sample).predict(180).iloc[-1]
    aware = RecurringAwareForecaster(2500.0).fit(sample).predict(180).iloc[-1]
    assert linear == pytest.approx(aware, rel=0.15)


def test_repr_shows_the_fitted_state():
    assert "unfitted" in repr(LinearForecaster())
    assert "fitted" in repr(LinearForecaster().fit(steady_frame()))
