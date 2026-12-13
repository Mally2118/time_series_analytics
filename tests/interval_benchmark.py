"""Reproduce the interval audit using downloaded CBR and FRED data."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from backend import data, engine
from tests.reference_browser import cases


def main(folder):
    source = cases()
    frames = {name: source[name] for name in ("monthly", "flat")}
    matches = re.findall(r"<td>(\d{2}\.\d{4})</td>\s*<td>[^<]+</td>\s*<td>([\d.]+)</td>",
                         (folder / "tsa-cbr.html").read_text(encoding="utf-8-sig"))
    frames["inflation"] = pd.DataFrame(matches, columns=["Date", "Value"])
    for name in ("index", "yoy", "gdp", "retail"):
        path = folder / f"tsa-{name}.csv"
        if path.exists():
            frame = pd.read_csv(path).dropna()
            frame.columns = ["Date", "Value"]
            if name == "gdp":
                frame["Value"] /= 1_000_000
            frames[name] = frame
    for name, frame in frames.items():
        series, offset, period = data.prepare(frame, "Date", "Value")
        comp = engine.evaluate(series, period)
        key = "damped_holt" if name in ("inflation", "index", "yoy") else comp["winner"]
        print(name, len(series), series.index[0], series.index[-1], key,
              {s["id"]: round(s["mae"], 5) for s in comp["scores"] if "mae" in s})
        horizons = [6, 12, 24, len(series)//5] if name == "inflation" else [len(series)//5]
        for horizon in horizons:
            for window in (("all", "36") if name in ("inflation", "index", "yoy") else ("all",)):
                result, _ = engine.forecast(series, offset, period, comp, horizon, .95, key, residual_window=window)
                row = result["forecast"][-1]
                details = result["details"]
                print(horizon, window, row, json.dumps(details["residual_sample"]))
                if name in ("index", "yoy") and window == "all":
                    print("state", details["params"], details["initial"], details["final"], "mean", details["residual_mean"])
                    states = details["states"]
                    print("extreme dates", min(states, key=lambda row: row["error"])["date"],
                          max(states, key=lambda row: row["error"])["date"])
        if name == "inflation":
            train = series.iloc[:comp["split"]]
            actual = series.iloc[comp["split"]:]
            for window in ("all", "36"):
                result, _ = engine.forecast(train, offset, period, comp, len(actual), .95, key, residual_window=window)
                hits = sum(row["lower"] <= y <= row["upper"] for row, y in zip(result["forecast"], actual))
                print("holdout coverage", window, hits, len(actual))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
