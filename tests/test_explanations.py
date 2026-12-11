import numpy as np
import pandas as pd
import pytest

from backend import data, engine


def test_explanation_statistics_and_quantile_neighbors():
    frame = pd.read_csv(data.EXAMPLES / "annual.tsv", sep="\t")
    series, offset, season = data.prepare(frame, "Date", "Value")
    described = data.describe(series, offset, season)
    stats, evidence = described["stats"], described["explanation"]
    assert evidence["sum"] / stats["count"] == pytest.approx(stats["mean"])
    assert evidence["total"] / (stats["count"] - 1) == pytest.approx(stats["variance"])
    assert (evidence["medianLeft"] + evidence["medianRight"])/2 == pytest.approx(stats["median"])
    assert evidence["cross"] / evidence["timeSquares"] == pytest.approx(described["slope"])
    comparison = engine.evaluate(series, season)
    for score in comparison["scores"]:
        if score.get("mape") is not None:
            assert 100 * score["relative_sum"] / len(score["validation"]) == pytest.approx(score["mape"])
    result, paths = engine.forecast(series, offset, season, comparison, 5, .99)
    for i, row in enumerate(result["forecast"]):
        ordered = np.sort(paths[i])
        for bound, neighbor in zip(("lower", "upper"), result["details"]["quantileNeighbors"][i]):
            assert neighbor["left"] == ordered[neighbor["leftRank"] - 1]
            assert neighbor["right"] == ordered[neighbor["rightRank"] - 1]
            weight = neighbor["weight"]
            assert (1-weight)*neighbor["left"] + weight*neighbor["right"] == pytest.approx(row[bound])

