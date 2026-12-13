"""Reproduce the previous and adaptive forecasts on matched economic targets."""
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pandas as pd

from backend import data, engine


def previous_engine():
    legacy = types.ModuleType("backend.previous_forecaster")
    sys.modules[legacy.__name__] = legacy
    raw = subprocess.check_output(["git","show","989ce9b:backend/engine.py"])
    exec(compile(raw,"989ce9b/backend/engine.py","exec"),legacy.__dict__)
    return legacy


def previous_predictions(old, series, period, origins, depth):
    values = series.to_numpy()
    dates = data.dates_json(series.index)
    actual = np.concatenate([values[end:end+depth] for end in origins])
    scores = []
    for model in engine.NAMES:
        try:
            if origins[0] < engine.minimum_history(model,period):
                continue
            predictions = [old.fit(model,values[:end],period).point(depth) for end in origins]
            scores.append(dict(id=model,**engine.evaluate_predictions(actual,predictions,values,dates,origins,depth)))
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            continue
    return scores


def depth_metrics(scores, step):
    ranked = []
    for score in scores:
        if "validation" not in score:
            continue
        rows = [r for r in score["validation"] if r["step"]==step]
        mae = np.mean([r["absolute"] for r in rows])
        mape = np.mean([r["absolute"]/abs(r["actual"]) for r in rows])*100 if all(r["actual"] for r in rows) else None
        ranked.append(dict(id=score["id"],mae=mae,rmse=np.sqrt(np.mean([r["square"] for r in rows])),
                           mape=mape,da=100*np.mean([r["direction"] for r in rows])))
    baseline = next(s["mae"] for s in ranked if s["id"]=="naive")
    for score in ranked:
        score["skill"] = 1-score["mae"]/baseline if baseline else None
    return sorted(ranked,key=lambda s:s["mae"])


def main(cpi_path):
    old = previous_engine()
    cpi = pd.read_csv(cpi_path).dropna()
    cpi.columns = ["Date","Value"]
    for name in ("inflation","cpi","gdp","monthly","turn","flat"):
        frame = cpi if name=="cpi" else pd.read_csv(data.EXAMPLES/data.DEMOS[name][1],sep="\t")
        series,_,period = data.prepare(frame,"Date","Value")
        horizons = (1,3,6,12,24) if period==12 else ((1,3,6) if period==4 else (1,3))
        depth = horizons[-1]
        end = len(series)-depth
        print(f"\n{name} · {len(series)} · {series.index[0].date()} — {series.index[-1].date()}",flush=True)
        for label, origins in (("обычная",[min(len(series)*4//5,end)]),("сопоставимые",[i for i in range(end-5,end+1)])):
            before = previous_predictions(old,series,period,origins,depth)
            after = engine.evaluate(series,period,"walk" if len(origins)>1 else "holdout",depth,
                                    window="auto",origins_override=origins,ensemble=True)
            print("Отсечения",label, str(series.index[origins[0]-1].date()),"—",str(series.index[origins[-1]-1].date()),flush=True)
            for h in horizons:
                results = [depth_metrics(scores,h) for scores in (before,after["scores"])]
                def fmt(value):
                    return "—" if value is None else f"{value:.4f}"
                for tag,group in zip(("до","после"),results):
                    winner=group[0]
                    print("| "+" | ".join([name,label,str(h),tag,winner["id"],*[fmt(winner[k]) for k in ("mae","rmse","mape","da","skill")]])+" |",flush=True)
            print("Ансамбль",after["ensemble"].get("mae"),"лучшая общая MAE",min(s["mae"] for s in after["scores"] if "mae"in s),flush=True)
        if name in ("inflation","cpi"):
            print("ARIMA, фиксированные окна, 6 последних отсечений × 6 шагов",flush=True)
            for window in (None,24,36,60,120):
                origins=list(range(len(series)-11,len(series)-5))
                if window and window>origins[0]:
                    continue
                p,_=engine.history_grid("arima",series.to_numpy(),0,origins,6,12,window,True)
                obs=np.stack([series.to_numpy()[i:i+6] for i in origins])
                print(window,float(np.mean(np.abs(obs-p))),flush=True)
            for key in ("ses","holt","damped_holt","winters","arima"):
                fitted=engine.fit(key,series.to_numpy(),period)
                audit=engine.audit(fitted,data.dates_json(series.index),period if key in engine.SEASONAL else None,False)
                print(key,audit["params"],audit["arima"]["order"] if audit["arima"] else None,audit["initial"],flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
