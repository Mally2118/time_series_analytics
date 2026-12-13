from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from backend import data, engine
from backend.browser import dispatch


def sample(freq="MS",count=141):
    return pd.DataFrame({"date":pd.date_range("2015",periods=count,freq=freq),
                         "y":np.arange(count,dtype=float)+np.sin(np.arange(count))})


@pytest.mark.parametrize("freq",["MS","ME","QS","QE","YS","YE"])
def test_missing_calendar_steps(freq):
    frame = sample(freq,20)
    series,offset,_ = data.prepare(frame.drop([5,6]),"date","y",allow_gaps=True)
    preview,report = data.resolve_gaps(series,offset,dict(method="linear"))
    assert preview is None and report["expected"]==20 and report["actual"]==18
    expected = np.linspace(frame.y[4],frame.y[7],4)[1:3]
    assert [r["value"] for r in report["gaps"]]==pytest.approx(expected)
    filled,_ = data.resolve_gaps(series,offset,dict(method="forward",confirmed=True))
    assert filled.iloc[5]==filled.iloc[6]==frame.y[4]


def test_workbook_shape_and_provenance():
    frame = sample()
    frame.loc[[94,96],"y"] = [3.7,3.6]
    raw = frame.drop(95).to_csv(index=False,sep="\t").encode()
    params = dict(filename="series.tsv",date="date",value="y",header=1)
    report = dispatch("/validate",params,None,raw)["report"]
    assert report["expected"]==141 and report["actual"]==140
    assert [r["date"] for r in report["gaps"]]==["2022-12-01"]
    params["repair"] = dict(method="linear",confirmed=True)
    result = dispatch("/validate",params,None,raw)
    exported = pd.read_excel(BytesIO(data.prepared_excel(result)))
    assert exported.iloc[95,1]==pytest.approx(3.65)
    assert exported.iloc[95,2]=="Восстановлено" and exported.iloc[96,2]=="Факт"
    restored = pd.Series(result["values"],index=pd.to_datetime(result["dates"]))
    restored.attrs["repairs"] = result["repairs"]
    comparison = engine.evaluate(restored,12,"walk",1,model_names=["naive"])
    forecast,_ = engine.forecast(restored,pd.offsets.MonthBegin(),12,comparison,3,.95)
    assert forecast["details"]["states"][95]["repair"]=="linear"
    assert 95 not in forecast["details"]["residual_indices"]
    params["repair"] = dict(method="manual",confirmed=True,manual={"2022-12-01":"3,8"})
    assert dispatch("/validate",params,None,raw)["values"][95]==3.8
    params["repair"] = dict(method="range",confirmed=True,start="2023-01-01",end="2026-09-01")
    assert dispatch("/validate",params,None,raw)["stats"]["count"]==45
    params["repair"]["start"]="2022-11-01"
    with pytest.raises(ValueError,match="непрерывный"):
        dispatch("/validate",params,None,raw)


@pytest.mark.parametrize("mode",["holdout","walk","rolling"])
def test_forecast_does_not_consume_right_endpoint(mode):
    def replay(change):
        frame = sample(count=50)
        frame.loc[40,"y"] += change
        series,offset,period = data.prepare(frame.drop([39,42]),"date","y",allow_gaps=True)
        filled,_ = data.resolve_gaps(series,offset,dict(method="linear",confirmed=True))
        return engine.evaluate(filled,period,mode,3,economics={},origins_override=[40] if mode=="holdout" else [40,41,42])
    before,after = replay(0),replay(100)
    assert len(before["scores"])==4
    for a,b in zip(before["scores"],after["scores"]):
        if a.get("excluded"):
            continue
        first = [r for r in a["validation"] if r["origin"]==before["origins"][0]]
        assert [r["step"] for r in first]==[1,2]
        assert [r["point"] for r in first]==pytest.approx([r["point"] for r in b["validation"][:2]])
        assert all(r["date"]!="2018-07-01" for r in a["validation"])
        assert a["mae"]==pytest.approx(np.mean([r["absolute"] for r in a["validation"]]))


def test_irregular_dates_and_duplicates():
    frame = sample(count=12)
    frame["date"] += pd.to_timedelta([1,4,0,3,7,0,1,6,9,10,2,4],unit="D")
    with pytest.raises(ValueError,match="Нерегуляр"):
        data.prepare(frame,"date","y",allow_gaps=True)
    with pytest.raises(ValueError,match="повторяющиеся"):
        data.prepare(pd.concat([frame,frame.iloc[:1]]),"date","y",allow_gaps=True)
