"""Forecasting and audit data, independent of HTTP and UI."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt, ExponentialSmoothing
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox

from .data import dates_json

NAMES = {"naive": "Наивная", "holt": "Холта", "winters": "Хольта–Уинтерса"}
PATHS = 5000
MAX_HORIZON = 2000


@dataclass
class Fit:
    values: np.ndarray
    model: object = None
    optimization: dict | None = None

    def point(self, horizon):
        return (np.repeat(self.values[-1], horizon) if self.model is None
                else np.asarray(self.model.forecast(horizon)))

    def fitted(self):
        return (np.r_[np.nan, self.values[:-1]] if self.model is None
                else np.asarray(self.model.fittedvalues))

    def simulations(self, innovations):
        if self.model is None:
            return self.values[-1] + np.cumsum(innovations, axis=0)
        return np.asarray(self.model.simulate(
            len(innovations), anchor="end", repetitions=innovations.shape[1],
            error="add", random_errors=innovations,
        ))


def fit(name, y, period):
    if name == "naive":
        return Fit(y)
    if name == "holt":
        spec = Holt(y, initialization_method="estimated")
    elif name == "winters" and period and len(y) >= 2 * period:
        spec = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=period,
                                    initialization_method="estimated")
    else:
        raise ValueError("Для сезонной модели нужны два полных цикла.")
    level, trend, seasonal = spec.initial_values()
    model = spec.fit(optimized=True, method="L-BFGS-B")
    if not model.mle_retvals.success or not np.isfinite(model.sse):
        raise ValueError("Численная оптимизация не сошлась.")
    return Fit(y, model, {"method": "L-BFGS-B", "converged": bool(model.mle_retvals.success),
                          "iterations": int(getattr(model.mle_retvals, "nit", 0)),
                          "level": float(level), "trend": float(trend), "seasonal": np.asarray(seasonal).tolist()})


def evaluate(series, period):
    values = series.to_numpy()
    dates = dates_json(series.index)
    split = 4 * len(values) // 5
    train, actual = values[:split], values[split:]
    scores = []
    for key in NAMES:
        entry = {"id": key}
        try:
            if key == "winters":
                if period is None:
                    raise ValueError("Для этой частоты сезонный период не задан.")
                if len(train) < max(2 * period, period + 5):
                    raise ValueError(f"В обучении {len(train)} наблюдений, требуется {max(2 * period, period + 5)}.")
            pred = fit(key, train, period).point(len(actual))
            error = actual - pred
            if not np.isfinite(error).all():
                raise ValueError("Получен некорректный проверочный прогноз.")
            absolute = np.abs(error)
            squares = error ** 2
            mse = float(squares.mean())
            with np.errstate(over="ignore"):
                relative = absolute / np.abs(actual) if np.all(actual != 0) else None
                mape = float(np.mean(relative) * 100) if relative is not None else None
            entry.update(mae=float(absolute.mean()), mse=mse, rmse=float(np.sqrt(mse)),
                         mape=mape if mape is None or np.isfinite(mape) else None,
                         absolute_sum=float(absolute.sum()), square_sum=float(squares.sum()),
                         relative_sum=float(relative.sum()) if mape is not None and np.isfinite(mape) else None,
                         validation=[{"date": date, "actual": a, "point": p, "error": e,
                                      "absolute": ab, "square": sq}
                                     for date, a, p, e, ab, sq in zip(
                                         dates[split:], actual.tolist(), pred.tolist(), error.tolist(),
                                         absolute.tolist(), squares.tolist())])
        except (ValueError, FloatingPointError, OverflowError) as exc:
            entry["excluded"] = str(exc)
        scores.append(entry)
    winner = min((score for score in scores if "mae" in score), key=lambda score: score["mae"])
    return {"split": split, "scores": scores, "winner": winner["id"]}


def audit(fitted, dates, period):
    y, model = fitted.values, fitted.model
    pred = fitted.fitted()
    errors = y - pred
    rows = [{"date": date, "actual": float(y[i]), "point": float(pred[i]) if np.isfinite(pred[i]) else None,
             "error": float(errors[i]) if np.isfinite(errors[i]) else None}
            for i, date in enumerate(dates)]
    params, initial, final = {}, {}, {"last": float(y[-1])}
    if model is not None:
        p = model.params
        params = {"alpha": float(p["smoothing_level"]), "beta": float(p["smoothing_trend"])}
        initial = {"level": float(p["initial_level"]), "trend": float(p["initial_trend"])}
        final.update(level=float(model.level[-1]), trend=float(model.trend[-1]))
        for i, row in enumerate(rows):
            row.update(level=float(model.level[i]), trend=float(model.trend[i]))
        if period:
            params["gamma"] = float(p["smoothing_seasonal"])
            initial["seasonal"] = p["initial_seasons"].tolist()
            final["seasonal"] = model.season[-period:].tolist()
            for i, row in enumerate(rows):
                row["seasonal"] = float(model.season[i])
    return {"params": params, "initial": initial, "final": final, "states": rows,
            "sse": float(np.nansum(errors ** 2)), "period": period, "optimization": fitted.optimization}


def forecast(series, offset, period, comparison, horizon, confidence, choice="auto", seed=42):
    key = comparison["winner"] if choice == "auto" else choice
    score = next(item for item in comparison["scores"] if item["id"] == key)
    if "excluded" in score:
        raise ValueError(score["excluded"])
    fitted = fit(key, series.to_numpy(), period)
    points = fitted.point(horizon)
    details = audit(fitted, dates_json(series.index), period if key == "winters" else None)
    errors = np.array([item["error"] for item in details["states"] if item["error"] is not None])
    mean = float(errors.mean())
    residuals = errors - mean
    diagnostics = None
    if len(errors) >= 15 and np.ptp(errors) > 0:
        lag = min(10, len(errors)//5)
        lb = acorr_ljungbox(errors, lags=[lag]).iloc[0]
        diagnostics = {"acf": acf(errors, nlags=min(40, len(errors)-1)).tolist(), "lag": lag,
                       "q": float(lb.lb_stat), "p": float(lb.lb_pvalue),
                       "cross": float(np.dot(residuals[1:],residuals[:-1])),
                       "total": float(np.dot(residuals,residuals))}
    rng = np.random.default_rng(seed)
    innovations = rng.choice(residuals, size=(horizon, PATHS), replace=True)
    simulations = fitted.simulations(innovations)
    if not np.isfinite(simulations).all() or not np.isfinite(points).all():
        raise ValueError("Получены нечисловые результаты. Проверьте масштаб ряда.")
    quantiles = [(1 - confidence) / 2, (1 + confidence) / 2]
    low, high = np.quantile(simulations, quantiles, axis=1)
    fractional_ranks = np.asarray(quantiles) * (PATHS - 1)
    left = np.floor(fractional_ranks).astype(int)
    right = np.ceil(fractional_ranks).astype(int)
    partition = np.partition(simulations, np.unique(np.r_[left, right]), axis=1)
    quantile_neighbors = [[
        {"leftRank": int(a) + 1, "rightRank": int(b) + 1, "weight": float(rank-a),
         "left": float(path[a]), "right": float(path[b])}
        for a,b,rank in zip(left,right,fractional_ranks)
    ] for path in partition]
    dates = dates_json(pd.date_range(series.index[-1], periods=horizon + 1, freq=offset)[1:])
    final = details["final"]
    components = [{"step": h, "base": final.get("level", final["last"]),
                   "trend": h * final.get("trend", 0.0),
                   "seasonal": final["seasonal"][(h - 1) % period] if key == "winters" else 0.0}
                  for h in range(1, horizon + 1)]
    result = {
        "model": key, "reason": ("Минимальная MAE на проверочной выборке. Модель переобучена на всём ряде."
                                if choice == "auto" else "Модель выбрана вручную и обучена на всём ряде."),
        "mae": score["mae"], "confidence": confidence, "seed": seed, "horizon": horizon,
        "forecast": [{"date": date, "point": p, "lower": lo, "upper": hi}
                     for date, p, lo, hi in zip(dates, points.tolist(), low.tolist(), high.tolist())],
        "details": {**details, "components": components, "residual_mean": mean,
                    "residual_sum": float(errors.sum()),
                    "centered": residuals.tolist(), "quantiles": quantiles, "paths": PATHS,
                    "quantileNeighbors": quantile_neighbors,
                    "diagnostics": diagnostics},
    }
    return result, simulations


def histogram(simulations, step):
    return histogram_rows(*histogram_counts(simulations[step - 1]))


def histogram_counts(path):
    lo, hi = float(np.min(path)), float(np.max(path))
    resolution = float(np.spacing(max(abs(lo), abs(hi)))) * 32
    bounds = (lo - resolution, hi + resolution) if hi - lo < resolution and resolution else None
    return np.histogram(path, bins=25, range=bounds)


def histogram_rows(counts, edges):
    return [{"lower": float(lo), "upper": float(hi), "count": int(count)}
            for lo, hi, count in zip(edges, edges[1:], counts)]

