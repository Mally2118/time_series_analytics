import numpy as np
import pandas as pd
import pytest

from backend import data, engine
from backend.econometric import Specification, choose_form


def monthly_demo(key):
    frame = pd.read_csv(data.EXAMPLES/data.DEMOS[key][1],sep="\t")
    return data.prepare(frame,"Date","Value")


@pytest.mark.parametrize(("spec","values"),[
    (Specification("difference",(0,1,0)), 100+np.cumsum(np.random.default_rng(42).normal(.2,.3,80))),
    (Specification("log",(0,1,0)), np.exp(4+np.cumsum(np.random.default_rng(42).normal(.01,.02,80)))),
    (Specification("seasonal",(0,0,0),(0,1,0,12)),
     100+np.arange(80)*.2+np.tile(np.arange(12),7)[:80]+np.random.default_rng(42).normal(0,.3,80)),
])
def test_state_space_differs_once_and_restores_distribution(spec,values):
    fitted = spec.fit(values)
    forecast = fitted.point(15)
    limits = fitted.interval(15,.95)
    trend = fitted.specification["intercept"]*fitted.scale
    expected = values[-1]+trend*np.arange(1,16)
    if spec.transform == "log":
        expected = values[-1]*np.exp(trend*np.arange(1,16))
        assert np.all(limits[:,1]-forecast > forecast-limits[:,0])
    if spec.transform == "seasonal":
        expected = np.resize(values[-12:],15)+trend*(1+np.arange(15)//12)
    assert forecast == pytest.approx(expected,abs=1e-5)
    assert np.all(limits[:,0]<forecast) and np.all(forecast<limits[:,1])


def test_default_walk_uses_all_common_unseen_targets_and_training_choices_are_causal():
    series,offset,period = monthly_demo("hicp")
    params = dict(learningWindow="auto")
    context = dict(indicator="Базовый индекс цен")
    first,_ = engine.compare_window(series,offset,period,params,economics=context)
    assert first["mode"]=="walk" and first["horizon"]==1
    assert len(first["origins"])==72
    assert [s["id"] for s in first["scores"]]==["naive","damped_holt","winters","arima"]
    forecastable = [s for s in first["scores"] if "validation" in s]
    assert all([r["date"] for r in s["validation"]]==data.dates_json(series.index[-72:]) for s in forecastable)
    future = series.copy()
    future.iloc[first["split"]:] += 20
    second = engine.evaluate(future,period,"walk",1,model_names=("naive","arima"),window="auto",economics=context)
    a,b = (next(s for s in result["scores"] if s["id"]=="arima") for result in (first,second))
    assert a["econometric"]==b["econometric"]
    assert a["validation"][0]["point"]==b["validation"][0]["point"]
    assert a["validation"][1]["point"]!=b["validation"][1]["point"]


def test_indicator_controls_log_and_index_forecast_is_consistent():
    series,offset,period = monthly_demo("inflation")
    _,info = choose_form(series.to_numpy(),period,"Темп роста или прироста",1)
    assert "log" not in {c["transform"] for c in info["candidates"]}
    series,offset,period = monthly_demo("hicp")
    rows = [dict(date=date,point=float(140+i)) for i,date in enumerate(data.dates_json(
        pd.date_range(series.index[-1],periods=15,freq=offset)[1:]))]
    assert engine.derived_inflation(series,rows,"Темп роста или прироста",period)==[]
    rates = engine.derived_inflation(series,rows,"Базовый индекс цен",period)
    assert rates[0]["denominator"] == series.iloc[-12]
    assert rates[12]["projected"] and rates[12]["denominator"]==rows[0]["point"]
    assert rates[12]["point"]==pytest.approx(100*(rows[12]["point"]/rows[0]["point"]-1))


def test_custom_calendar_range_has_its_own_chronological_split():
    series,offset,period = monthly_demo("hicp")
    params = dict(trainingPreset="custom",trainingFrom="2024-01-01",trainingTo="2025-12-01")
    comp,selected = engine.compare_window(series,offset,period,params,economics={})
    assert len(selected)==24 and comp["split"]==19
    expected = data.dates_json(selected.index[19:])
    assert [row["date"] for row in comp["scores"][0]["validation"]]==expected


def test_joint_window_interval_and_matched_automatic_forecast_horizon():
    series,offset,period = monthly_demo("hicp")
    comp,selected = engine.compare_window(series,offset,period,dict(model="auto",horizon=12),economics={})
    assert comp["mode"]=="rolling" and comp["horizon"]==12 and len(comp["origins"])==6
    score = next(s for s in comp["scores"] if s["id"]=="arima")
    setup = score["econometric"]
    if len(setup["members"])>1:
        cal = setup["calibration"]
        assert cal["validationMAE"] < cal["bestSingleValidationMAE"]
    # Exercise the interval with a known pair even if the data reject a blend.
    setup["members"] = [dict(window=None,weight=.4),dict(window=60,weight=.6)]
    result,_ = engine.forecast(selected,offset,period,comp,12,.95,"arima")
    features = result["details"]["econometric"]
    assert features["seasonal"][-1] == 12
    assert features["intervalMethod"]=="paired"
    assert features["intervalCount"]>=8
    for i,r in enumerate(result["forecast"]):
        assert r["point"]==pytest.approx(sum(w["weight"]*w["points"][i] for w in features["members"])+features["bias"])
        assert r["upper"]>=r["lower"]
