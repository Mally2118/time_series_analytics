import numpy as np
import pandas as pd
import pytest

from backend import data, engine
from tests.reference_browser import cases


def test_arima_budget_aic_and_prediction_interval():
    values = np.random.default_rng(42).normal(size=48).cumsum()
    dates = pd.date_range("2020", periods=len(values), freq="MS")
    series = pd.Series(values, index=dates)
    chosen = engine.fit("arima", values, 12)
    metadata = chosen.specification
    assert 1 <= len(metadata["candidates"]) <= 8
    assert metadata["aic"] == pytest.approx(min(c["aic"] for c in metadata["candidates"] if c["aic"] is not None))
    assert metadata["aic"] == pytest.approx(2*metadata["k"]-2*metadata["llf"])
    comparison = engine.evaluate(series, 12, horizon=3)
    result, paths = engine.forecast(series, dates.freq, 12, comparison, 5, .95, "arima")
    assert paths is None
    expected = chosen.model.get_forecast(5)
    rows = result["forecast"]
    assert [row["point"] for row in rows] == pytest.approx(expected.predicted_mean * chosen.scale + chosen.center)
    assert np.asarray([[row["lower"],row["upper"]] for row in rows]) == pytest.approx(expected.conf_int() * chosen.scale + chosen.center)


def test_training_window_preserves_targets_and_future_isolation():
    dates = pd.date_range("2020", periods=60, freq="MS")
    values = np.random.default_rng(100).normal(size=60).cumsum()
    series = pd.Series(values,index=dates)
    config = dict(validationMode="holdout", validationHorizon=6)
    full, _ = engine.compare_window(series, dates.freq, 12, config)
    focused, selected = engine.compare_window(series, dates.freq, 12, dict(config,trainingPreset="3"),full)
    reference = next(s for s in full["scores"] if s["id"]=="arima")
    narrow = next(s for s in focused["scores"] if s["id"]=="arima")
    assert [r["date"] for r in reference["validation"]] == [r["date"] for r in narrow["validation"]]
    changed = selected.copy()
    changed.iloc[focused["split"]:] += 100
    fitted = engine.fit("arima",changed.iloc[:focused["split"]].to_numpy(),12)
    assert [r["point"] for r in narrow["validation"]] == pytest.approx(fitted.point(6))


def test_naive_zero_and_nonzero_innovations():
    fitted = engine.fit("naive", np.array([3., 5., 8.]), None)
    innovations = np.array([[1., -1.], [2., 4.], [-5., 0.]])
    assert fitted.simulations(innovations) == pytest.approx(np.array([[9., 7.], [11., 11.], [6., 11.]]))
    assert fitted.simulations(np.zeros((3, 1)))[:, 0] == pytest.approx(fitted.point(3))


@pytest.mark.parametrize("name", ["ses", "holt", "damped_holt", "winters", "damped_winters"])
def test_fitted_and_bootstrap_recursions(name):
    t = np.arange(60)
    values = 60 - .61 * t + 5 * np.cos(t * np.pi / 6) + np.random.default_rng(42).normal(size=len(t))
    period = 12 if name in engine.SEASONAL else None
    fitted = engine.fit(name, values, period)
    audit = engine.audit(fitted, list(map(str, t)), period)
    p = audit["params"]
    phi, alpha, beta, gamma = p.get("phi", 1), p["alpha"], p.get("beta", 0), p.get("gamma", 0)
    if name in engine.DAMPED:
        assert .8 <= phi <= .995

    def replay(state, errors, observations=None):
        level, trend = state["level"], state.get("trend", 0)
        season = list(state.get("seasonal", [0]))
        for i, error in enumerate(errors):
            slot = i % len(season)
            carried = level + phi * trend
            point = carried + season[slot]
            observation = observations[i] if observations is not None else point + error
            new_level = alpha * (observation-season[slot]) + (1-alpha) * carried
            trend = beta * (new_level-level) + (1-beta) * phi * trend
            season[slot] = gamma * (observation-carried) + (1-gamma) * season[slot]
            level = new_level
            yield point, observation

    one_step, _ = np.array(list(replay(audit["initial"], np.zeros(len(t)), values))).T
    assert fitted.fitted() == pytest.approx(one_step)
    assert audit["sse"] == pytest.approx(np.sum((values-one_step)**2))
    errors = np.random.default_rng(9).normal(size=(120, 2))
    expected = np.array([list(replay(audit["final"], col)) for col in errors.T])[:, :, 1].T
    assert fitted.simulations(errors) == pytest.approx(expected)
    assert fitted.simulations(np.zeros((120, 2)))[:, 0] == pytest.approx(fitted.point(120))


def test_shared_rolling_origins_and_leakage():
    dates = pd.date_range("2010-01-01", periods=72, freq="MS")
    t = np.arange(len(dates))
    series = pd.Series(10 + .5*t + 3*np.sin(t*np.pi/6), index=dates)
    progress = []
    comp = engine.evaluate(series, 12, "rolling", 6, lambda *args: progress.append(args))
    assert len(comp["origins"]) == engine.MAX_ORIGINS
    assert progress[-1][:2] == (36, 36)
    first_end = comp["split"]
    changed = series.copy()
    changed.iloc[first_end:] += 1000
    alternative = engine.evaluate(changed, 12, "rolling", 6)
    expected = [(origin, h) for origin in comp["origins"] for h in range(1, 7)]
    for score, other in zip(comp["scores"], alternative["scores"]):
        rows = score["validation"]
        assert [(row["origin"], row["step"]) for row in rows] == expected
        assert [row["point"] for row in rows[:6]] == [row["point"] for row in other["validation"][:6]]
        assert score["mae"] == pytest.approx(np.mean([row["absolute"] for row in rows]))
        assert score["horizon_mae"] == pytest.approx(np.mean(
            np.asarray([row["absolute"] for row in rows]).reshape(-1, 6), axis=0))
    with pytest.raises(ValueError, match="две точки"):
        engine.evaluate(series.iloc[:8], None, "rolling", 2)


def test_damped_fit_uses_the_better_converged_start():
    quarter = cases()["quarter"].Value.to_numpy()
    fitted = engine.fit("damped_holt", quarter, 4)
    assert fitted.optimization["starts"] == 2
    assert fitted.model.sse == pytest.approx(169.2318, abs=.02)


def test_residual_windows_are_centered_independently():
    dates = pd.date_range("2010-01-01", periods=72, freq="MS")
    values = np.cumsum(np.r_[0, np.tile([7., -4.], 23), np.arange(25)/10])
    series = pd.Series(values, index=dates)
    comparison = engine.evaluate(series, 12)
    args = series, dates.freq, 12, comparison, 6, .95, "naive"
    full, _ = engine.forecast(*args)
    recent, paths = engine.forecast(*args, residual_window="24")
    custom, other = engine.forecast(*args, residual_window="custom", residual_from="2014-01-01", residual_to="2015-12-01")
    errors = np.diff(values)[-24:]
    assert recent["details"]["centered"] == pytest.approx(errors-errors.mean())
    assert recent["details"]["residual_sample"]["count"] == 24
    assert recent["details"]["residual_sample"]["std"] == pytest.approx(errors.std(ddof=1))
    assert recent["forecast"] == custom["forecast"]
    assert paths == pytest.approx(other)
    assert [r["point"] for r in full["forecast"]] == [r["point"] for r in recent["forecast"]]
    assert recent["forecast"][-1]["date"] == engine.forecast_end(series, dates.freq, 6)


def test_long_extrapolation_is_reported_without_clipping():
    series = pd.Series(np.linspace(80, 20, 72), index=pd.date_range("2010-01-01", periods=72, freq="MS"))
    comp = engine.evaluate(series, 12)
    plain, _ = engine.forecast(series, series.index.freq, 12, comp, 120, .95, "holt", bounds=(0, None))
    damped, _ = engine.forecast(series, series.index.freq, 12, comp, 120, .95, "damped_holt")
    assert plain["forecast"][-1]["point"] < 0
    assert plain["forecast"][-1]["date"] == "2025-12-01"
    assert abs(damped["details"]["components"][-1]["trend"]) < abs(plain["details"]["components"][-1]["trend"])
    assert any("границами" in warning for warning in plain["warnings"])
    assert any("экстраполяция" in warning for warning in plain["warnings"])
    for row in damped["forecast"]:
        assert row["lower"] <= row["upper"]
    shuffled = pd.DataFrame({"date": series.index, "value": series.to_numpy()}).sample(frac=1, random_state=4)
    sorted_series, offset, period = data.prepare(shuffled, "date", "value")
    assert sorted_series.index.equals(series.index)
    assert offset.freqstr == "MS" and period == 12
