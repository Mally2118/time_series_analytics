import numpy as np
import pandas as pd
import pytest

from backend.data import prepare
from backend.engine import evaluate, forecast


def test_scientific_import():
    frame = pd.DataFrame({"date": pd.date_range("2020", periods=8, freq="MS"),
                          "y": ["1.25E-9", "1,25е−9", "-1.25e-9", "−1,25Е-9"]*2})
    series, _, _ = prepare(frame, "date", "y")
    np.testing.assert_allclose(series, np.array([1,1,-1,-1]*2)*1.25e-9, atol=0)


@pytest.mark.parametrize("scale,ratio", [(100.,1.05), (1e-10,1.05), (10.,.96)])
def test_geometric_walk(scale, ratio):
    y = pd.Series(scale*ratio**np.arange(72), index=pd.date_range("2010", periods=72, freq="MS"))
    comparison = evaluate(y,12,mode="walk",horizon=1,economics={})
    assert comparison["winner"] == "arima"
    score = next(s for s in comparison["scores"] if s["id"]=="arima")
    assert score["econometric"]["transform"] == "log"
    assert score["mae"] < y.max()*1e-10
    result, _ = forecast(y,pd.offsets.MonthBegin(),12,comparison,6,.95)
    np.testing.assert_allclose([r["point"] for r in result["forecast"]],
                               scale*ratio**np.arange(72,78),rtol=1e-10,atol=0)
