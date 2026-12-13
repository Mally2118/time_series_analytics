import numpy as np
import pandas as pd
import pytest

from backend import data, engine
from tests.reference_browser import cases


@pytest.mark.parametrize("name", ["naive","ses","holt","damped_holt","winters","arima"])
def test_walk_updates_causally(name):
    dates = pd.date_range("2020",periods=60,freq="MS")
    t = np.arange(len(dates))
    values = 50+.2*t+3*np.cos(t*np.pi/6)+np.random.default_rng(42).normal(size=len(t))
    origins = [42,43,44]
    points, estimates = engine.history_grid(name,values,0,origins,3,12,adaptive=True)
    assert len(estimates)==1
    assert points[0] == pytest.approx(engine.fit(name,values[:42],12).point(3))
    base = estimates[0][2]
    if isinstance(base,engine.ArimaFit):
        replay = base.model.append([(values[42]-base.center)/base.scale],refit=False)
        expected = np.asarray(replay.forecast(3))*base.scale+base.center
    else:
        innovation = np.zeros((4,1))
        innovation[0,0] = values[42]-points[0,0]
        expected = base.simulations(innovation)[1:,0]
    assert points[1] == pytest.approx(expected)
    changed = values.copy()
    changed[42:] += 50
    counterfactual,_ = engine.history_grid(name,changed,0,origins,3,12,adaptive=True)
    assert counterfactual[0] == pytest.approx(points[0])
    direct,_ = engine.history_grid(name,values,0,origins,3,12,window=36,adaptive=True)
    assert direct.shape == points.shape and np.isfinite(direct).all()


def test_da_zero_rule_and_ensemble_constraints():
    values = np.array([4.,4.,6.,4.])
    result = engine.evaluate_predictions(values[1:],np.array([4,4,8]),values,list("abcd"),[1,2,3],1)
    assert result["da"] == pytest.approx(100/3)
    assert [r["direction"] for r in result["validation"]] == [True,False,False]
    matrix = np.array([[0,4], [4,0], [0,8]],dtype=float)
    weights = engine.ensemble_weights(matrix,matrix @ np.array([.25,.75]))
    assert weights == pytest.approx([.25,.75])


def test_ensemble_external_targets_and_final_joint_interval():
    dates = pd.date_range("2020",periods=72,freq="MS")
    values = 40+np.sin(np.arange(72)/4)*3+np.random.default_rng(63).normal(size=72)
    series = pd.Series(values,index=dates)
    comp = engine.evaluate(series,12,"walk",3,ensemble=True)
    combined = comp["ensemble"]
    assert comp["winner"] != "ensemble" and combined["weights"]
    assert sum(x["weight"] for x in combined["weights"]) == pytest.approx(1)
    assert combined["calibration"]["end"] < combined["validation"][0]["date"]
    result, paths = engine.forecast(series,dates.freq,12,comp,3,.95,"ensemble")
    assert paths is None and result["details"]["ensemble"]["count"]>=8
    for i,row in enumerate(result["forecast"]):
        assert row["point"] == pytest.approx(sum(m["weight"]*m["points"][i] for m in result["details"]["ensemble"]["members"]))
        assert row["lower"] <= row["upper"]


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
