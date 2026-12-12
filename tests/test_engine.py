import numpy as np
import pandas as pd
import pytest

from backend import data, engine


def dataset(key):
    _, filename = data.DEMOS[key]
    return data.prepare(pd.read_csv(data.EXAMPLES / filename, sep="\t"), "Date", "Value")


@pytest.mark.parametrize(("key", "winner"), [("annual", "holt"), ("monthly", "winters"), ("stable", None)])
def test_comparison(key, winner):
    series, _, period = dataset(key)
    comp = engine.evaluate(series, period)
    if winner:
        assert comp["winner"] == winner
    assert comp["split"] == len(series) * 4 // 5
    k = comp["split"]
    for entry in comp["scores"]:
        if "excluded" in entry:
            assert entry["id"] in engine.SEASONAL and period is None
            continue
        model = engine.fit(entry["id"], series.to_numpy()[:k], period)
        predicted = model.point(len(series) - k)
        errors = series.to_numpy()[k:] - predicted
        assert entry["mae"] == pytest.approx(np.abs(errors).mean())
        assert entry["mse"] == pytest.approx(np.mean(errors**2))
        assert entry["rmse"] == pytest.approx(np.sqrt(entry["mse"]))
        assert entry["mape"] == pytest.approx(100*np.mean(np.abs(errors / series.to_numpy()[k:])))
        np.testing.assert_allclose([r["point"] for r in entry["validation"]], predicted)
    assert min((s for s in comp["scores"] if "mae" in s), key=lambda s:s["mae"])["id"] == comp["winner"]


@pytest.mark.parametrize(("key","model"), [("annual","naive"),("annual","holt"),("monthly","winters")])
def test_states_point_simulation(key, model):
    series, offset, period = dataset(key)
    comp = engine.evaluate(series, period)
    result, paths = engine.forecast(series, offset, period, comp, 16, .95, choice=model)
    details = result["details"]
    fitted = engine.fit(model, series.to_numpy(), period)
    point = fitted.point(16)
    np.testing.assert_allclose([r["point"] for r in result["forecast"]], point)
    np.testing.assert_allclose([r["base"]+r["trend"]+r["seasonal"] for r in details["components"]], point)
    assert paths.shape == (16,5000)
    assert np.mean(details["centered"]) == pytest.approx(0, abs=1e-12)
    assert result["forecast"][0]["date"] == (series.index[-1]+offset).date().isoformat()
    shocks = np.array([[1.], [2.], [-1.]])
    sims = fitted.simulations(shocks).ravel()
    if model == "naive":
        np.testing.assert_allclose(sims, series.iloc[-1]+shocks.ravel().cumsum())
        assert details["states"][0]["error"] is None
        return
    alpha, beta = (details["params"][p] for p in ("alpha","beta"))
    gamma = details["params"].get("gamma", 0)
    m = details["period"]
    level, trend = (details["initial"][p] for p in ("level","trend"))
    season = details["initial"].get("seasonal", []).copy()
    for i, row in enumerate(details["states"]):
        s = season[i % m] if m else 0
        base = level + trend
        assert row["point"] == pytest.approx(base + s)
        assert row["error"] == pytest.approx(row["actual"] - row["point"])
        next_level = alpha*(row["actual"]-s)+(1-alpha)*base
        trend = beta*(next_level-level)+(1-beta)*trend
        level = next_level
        assert row["level"] == pytest.approx(level)
        assert row["trend"] == pytest.approx(trend)
        if m:
            season[i % m] = gamma*(row["actual"]-base)+(1-gamma)*s
            assert row["seasonal"] == pytest.approx(season[i % m])
    assert details["sse"] == pytest.approx(fitted.model.sse)
    season = details["final"].get("seasonal", []).copy()
    for i, innovation in enumerate(shocks.ravel()):
        s = season[i % m] if m else 0
        base = level+trend
        expected = base+s+innovation
        assert sims[i] == pytest.approx(expected)
        level = base+alpha*innovation
        trend += alpha*beta*innovation
        if m:
            season[i % m] += gamma*innovation


def test_reproducible_nested_quantiles_and_changing_horizon():
    series, offset, period = dataset("monthly")
    comp = engine.evaluate(series, period)
    narrow, a = engine.forecast(series, offset, period, comp, 4, .8)
    wide, b = engine.forecast(series, offset, period, comp, 8, .99)
    np.testing.assert_array_equal(a, b[:4])
    np.testing.assert_allclose([r["lower"] for r in narrow["forecast"]], np.quantile(a, .1, axis=1))
    np.testing.assert_allclose([r["upper"] for r in narrow["forecast"]], np.quantile(a, .9, axis=1))
    for inner, outer in zip(narrow["forecast"], wide["forecast"]):
        assert outer["lower"] <= inner["lower"] <= inner["upper"] <= outer["upper"]
    assert sum(bin["count"] for bin in engine.histogram(b, 8)) == 5000
    assert len(wide["forecast"]) == 8
    _, different = engine.forecast(series, offset, period, comp, 4, .8, seed=43)
    assert not np.array_equal(a, different)


def test_zero_mape_and_seasonal_exclusion():
    s = pd.Series(np.r_[np.arange(19),0.], index=pd.date_range("2020",periods=20,freq="MS"))
    comp = engine.evaluate(s,12)
    assert all(r["mape"] is None for r in comp["scores"][:2])
    assert "требуется 24" in comp["scores"][2]["excluded"]
    with pytest.raises(ValueError):
        engine.forecast(s, s.index.freq, 12, comp, 2, .95, choice="winters")


@pytest.mark.parametrize(("labels","expected","period"), [
    ([str(y) for y in range(2010,2018)], "YS-JAN", None),
    ([f"{y}-Q{q}" for y in [2020,2021] for q in range(1,5)], "QS-JAN", 4),
    ([f"{m:02}.2020" for m in range(1,9)], "MS", 12),
    ([f"{d:02}.05.2024" for d in range(1,9)], "D", 7),
    (pd.date_range("2024-01-01",periods=8,freq="B"), "B", 5),
    (pd.date_range("2024-01-01 02:00",periods=8,freq="h"), "h", 24),
    (pd.date_range("2024-01-31",periods=8,freq="ME"), "ME", 12),
])
def test_date_formats_and_frequencies(labels, expected, period):
    frame = pd.DataFrame({"d":labels,"y":range(8)}).iloc[::-1]
    s, offset, season = data.prepare(frame,"d","y")
    assert s.index.is_monotonic_increasing and season == period
    assert offset.freqstr == expected


def test_bad_dates_values_duplicates_and_grid():
    frame = pd.DataFrame({"d":pd.date_range("2023-01-01",periods=9,freq="MS").astype(str),"y":range(9)})
    with pytest.raises(ValueError,match="Частота не определена"):
        data.prepare(frame.drop(2),"d","y")
    with pytest.raises(ValueError,match="2023-03-01"):
        data.prepare(frame.drop(2),"d","y","MS")
    bad = frame.astype(str)
    bad.loc[0,"d"] = "некорректная дата"
    bad.loc[3,"y"] = ""
    bad.loc[5,"d"] = bad.loc[4,"d"]
    with pytest.raises(ValueError,match="некорректные или пустые даты.*значения.*повторяющиеся"):
        data.prepare(bad,"d","y")

