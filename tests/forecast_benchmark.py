"""Compare all six models on fixed cases and two downloaded economic series."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from backend import data, engine
from tests.reference_browser import cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inflation", type=Path, help="Bank of Russia HTML table, January 2015–December 2025")
    parser.add_argument("cpi", type=Path, help="FRED RUSCPALTT01IXNBM CSV")
    args = parser.parse_args()
    source = cases()
    datasets = {key: source[key] for key in ("annual", "monthly", "flat")}
    matches = re.findall(r"<td>(\d{2}\.\d{4})</td>\s*<td>[^<]+</td>\s*<td>([\d.]+)</td>",
                         args.inflation.read_text(encoding="utf-8-sig"))
    inflation = pd.DataFrame(matches, columns=["Date", "Value"])
    assert len(inflation) == 132 and "06.2022" in set(inflation.Date)
    datasets["inflation"] = inflation
    cpi = pd.read_csv(args.cpi).rename(columns={"observation_date": "Date", "RUSCPALTT01IXNBM": "Value"})
    datasets["cpi"] = cpi.loc[cpi.Date.between("1992-01-01", "2022-03-01")]

    def monthly(values):
        return pd.DataFrame({"Date": pd.date_range("1980-01-01", periods=len(values), freq="MS"), "Value": values})

    rng = np.random.default_rng(42)
    t = np.arange(84)
    datasets["break"] = monthly(40 + np.where(t >= 63, 24, 0) + rng.normal(size=len(t)))
    datasets["turn"] = monthly(30 + .8 * np.minimum(t, 56) - 1.4 * np.maximum(t-56, 0) + rng.normal(size=len(t)))
    t = np.arange(540)
    datasets["long"] = monthly(40 + .03*t + 3*np.cos(t*np.pi/6) + rng.normal(size=len(t)))
    print("case | N | validation | winner | " + " | ".join(engine.NAMES))
    for key, frame in datasets.items():
        series, offset, period = data.prepare(frame, "Date", "Value")
        for mode, horizon in (("holdout", 1), ("rolling", 6 if period else 4)):
            comp = engine.evaluate(series, period, mode, horizon)
            errors = ["—" if "excluded" in s else f"{s['mae']:.4f}" for s in comp["scores"]]
            print(f"{key} | {len(series)} | {mode} ({len(comp['origins'])}×{comp['horizon']})"
                  f" | {comp['winner']} | " + " | ".join(errors))
            for entry in comp["scores"]:
                if "excluded" in entry and (entry["id"] not in engine.SEASONAL or period):
                    print(entry["id"], entry["excluded"])


if __name__ == "__main__":
    main()
