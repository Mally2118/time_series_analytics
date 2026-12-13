"""Compare releases on exactly the same origins and original-scale forecasts."""
import subprocess
import sys
import types

import pandas as pd

from backend import data, engine
from .adaptive_benchmark import depth_metrics


def previous():
    name = "backend.economy_baseline"
    module = types.ModuleType(name)
    sys.modules[name] = module
    raw = subprocess.check_output(["git","show","ef1ac43:backend/engine.py"])
    exec(compile(raw,"ef1ac43/backend/engine.py","exec"),module.__dict__)
    return module


def render(score):
    if not score:
        return "—"
    values = (score[k] for k in ("mae","rmse","mape","da","skill"))
    return score["id"]+" · "+" / ".join("—" if v is None else f"{v:.4f}" for v in values)


def main():
    old = previous()
    for key in ("hicp","inflation","gdp","monthly","turn","flat"):
        frame = pd.read_csv(data.EXAMPLES/data.DEMOS[key][1],sep="\t")
        series,_,period = data.prepare(frame,"Date","Value")
        horizons = (1,3,6,12) if period == 12 else (1,3,6) if period == 4 else (1,3)
        depth = horizons[-1]
        indicator = data.DEMO_INDICATORS.get(key,"")
        options = dict(indicator=indicator)
        print(f"\n{key} · {len(series)} · {series.index[0].date()} — {series.index[-1].date()}",flush=True)
        for mode,steps in (("walk",1),("rolling",depth)):
            origins,_,_,_ = engine.validation_plan(len(series),period,mode,steps,True)
            before = old.evaluate(series,period,mode,steps,window="auto",origins_override=origins)
            after = engine.evaluate(series,period,mode,steps,window="auto",origins_override=origins,economics=options)
            print(f"{mode} · {len(origins)} · {series.index[origins[0]-1].date()} — {series.index[origins[-1]-1].date()}",flush=True)
            for h in horizons if mode=="rolling" else (1,):
                a,b = (depth_metrics(c["scores"],h) for c in (before,after))
                # Rank on the entire validation task, then show step-specific errors.
                a_best = next(s for s in a if s["id"]==before["winner"])
                b_best = next(s for s in b if s["id"]==after["winner"])
                print("| "+" | ".join([key,mode,str(h),render(a_best),render(b_best),
                                       render(next((s for s in b if s["id"]=="arima"),None))])+" |",flush=True)
        origins,_,_,_ = engine.validation_plan(len(series),period,"rolling",depth,True)
        for title,window,overrides in (("level",None,dict(transform="level",combination=False,correction=False)),
                ("transform",None,dict(combination=False,correction=False)),
                ("window","auto",dict(combination=False,correction=False)),
                ("blend","auto",dict(correction=False)),("bias","auto",{})):
            result = engine.evaluate(series,period,"rolling",depth,window=window,origins_override=origins,
                                     model_names=("naive","arima"),economics=dict(options,**overrides))
            score = result["scores"][1]
            config = score.get("econometric",{})
            print(title,score.get("mae"),config.get("transform"),config.get("order"),config.get("seasonal"),
                  config.get("members"),config.get("bias"),score.get("excluded"),flush=True)


if __name__ == "__main__":
    main()
