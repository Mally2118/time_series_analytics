"""Print MAE / RMSE for the two six-model rosters on identical targets."""
import pandas as pd

from backend import data, engine


def main():
    names = [*engine.NAMES, "damped_winters"]
    for key in ("annual", "monthly", "flat", "inflation", "gdp", "turn"):
        frame = pd.read_csv(data.EXAMPLES / data.DEMOS[key][1], sep="\t")
        series, _, period = data.prepare(frame, "Date", "Value")
        checks = [("holdout", None), *(("rolling", h) for h in ((6, 12, 24) if period == 12 else (3,)))]
        for mode, horizon in checks:
            comp = engine.evaluate(series, period, mode, horizon, model_names=names)
            scores = {s["id"]: s for s in comp["scores"]}
            ranked = sorted((s for s in scores.values() if "mae" in s), key=lambda s: s["mae"])
            before = next(s for s in ranked if s["id"] != "arima")
            after = next(s for s in ranked if s["id"] != "damped_winters")

            def metrics(s, label=False):
                return ((s["id"] + " ") if label else "") + (
                    f"{s['mae']:.4f} / {s['rmse']:.4f}" if "mae" in s else "—")

            print("| " + " | ".join([key, str(len(series)), mode, f"{len(comp['origins'])}×{comp['horizon']}",
                metrics(before, True), metrics(after, True), metrics(scores["damped_winters"]), metrics(scores["arima"])]) + " |",
                flush=True)


if __name__ == "__main__":
    main()
