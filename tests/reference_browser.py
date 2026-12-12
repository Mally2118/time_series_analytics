"""Generate native Statsmodels reference cases for the WebAssembly differential test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend import data, engine


def cases():
    annual = pd.read_csv(data.EXAMPLES / "annual.tsv", sep="\t")
    monthly = pd.read_csv(data.EXAMPLES / "monthly.tsv", sep="\t")
    stable = pd.read_csv(data.EXAMPLES / "stable.tsv", sep="\t")
    def indexed(freq, n, values):
        return pd.DataFrame({"Date": pd.date_range("2001-01-01", periods=n, freq=freq).astype(str), "Value": values})
    return {
        "annual": annual, "monthly": monthly, "flat": annual.assign(Value=30.),
        "stable": stable, "negative": annual.assign(Value=annual.Value-400),
        "zero": annual.assign(Value=annual.Value.where(annual.index!=29,0)),
        "short": annual.iloc[:8], "cycles": monthly.iloc[:20], "gap": monthly.drop(10),
        "duplicate": pd.concat([monthly,monthly.iloc[:1]],ignore_index=True),
        "monthEnd": indexed("ME",40,np.arange(40.) + 4*np.sin(np.arange(40.)*np.pi/6)),
        "quarter": indexed("QE",32,np.arange(32.) + np.tile([0.,2.,-3.,3.],8)),
    }


def make_reference():
    references = {}
    for key, frame in cases().items():
        row = {"file": frame.to_csv(sep="\t",index=False)}
        references[key] = row
        try:
            s, offset, m = data.prepare(frame,"Date","Value")
            comp = engine.evaluate(s,m)
            forecasts = {}
            for score in comp["scores"]:
                if "excluded" not in score:
                    fit = engine.fit(score["id"],s.to_numpy(),m)
                    audit = engine.audit(fit,data.dates_json(s.index),m if score["id"] in engine.SEASONAL else None)
                    forecasts[score["id"]] = dict(point=fit.point(5).tolist(), sse=audit["sse"], params=audit["params"])
            row.update(scale=float(max(1,np.ptp(s))), winner=comp["winner"], forecasts=forecasts,
                       mae={a["id"]:a.get("mae") for a in comp["scores"]})
        except ValueError as exc:
            row["error"] = str(exc)
    return references


if __name__ == "__main__":
    Path("frontend/browser/reference.json").write_text(json.dumps(make_reference(), ensure_ascii=False,indent=2),encoding="utf-8")

