"""Forecasting and audit data, independent of HTTP and UI."""
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt, ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.stattools import acf, adfuller
from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning
from statsmodels.stats.diagnostic import acorr_ljungbox

from .data import dates_json

NAMES = {"naive": "Наивная", "holt": "Холта", "winters": "Хольта–Уинтерса",
         "ses": "SES", "damped_holt": "Холта с затуханием",
         "arima": "ARIMA"}
SEASONAL = {"winters", "damped_winters"}
DAMPED = {"damped_holt", "damped_winters"}
MAX_ORIGINS = 6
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
        # Replay the fitted smoothing equations with y* = one-step mean + error.
        # Statsmodels simulate uses an innovations trend coefficient, whereas
        # its classical fit updates trend using the newly smoothed level.
        model = self.model
        params = model.params
        alpha = params["smoothing_level"]
        beta = params["smoothing_trend"] if model.model.has_trend else 0
        phi = params["damping_trend"] if model.model.damped_trend else 1
        period = model.model.seasonal_periods if model.model.has_seasonal else 0
        paths = np.empty_like(innovations, dtype=float)
        level = np.full(innovations.shape[1], model.level[-1])
        trend = np.full_like(level, model.trend[-1] if model.model.has_trend else 0)
        if period:
            seasonal = np.repeat(model.season[-period:, None], innovations.shape[1], axis=1)
            gamma = params["smoothing_seasonal"]
        for i, error in enumerate(innovations):
            trend *= phi
            level += trend
            paths[i] = level + (seasonal[i % period] if period else 0) + error
            level += alpha * error
            trend += alpha * beta * error
            if period:
                seasonal[i % period] += gamma * error
        return paths


@dataclass
class ArimaFit(Fit):
    scale: float = 1.
    center: float = 0.
    specification: dict | None = None

    def point(self, horizon):
        return super().point(horizon) * self.scale + self.center

    def fitted(self):
        values = super().fitted() * self.scale + self.center
        values[:max(1, self.model.loglikelihood_burn)] = np.nan
        return values


def fit_arima(y):
    from statsmodels.tsa.arima.model import ARIMA

    if len(y) < 12 or not np.ptp(y):
        raise ValueError("Для ARIMA нужны минимум 12 наблюдений и непостоянный ряд.")
    scale = float(np.std(y))
    center = float(y[0])
    x = (y-center) / scale
    d, stationarity = 0, []
    while len(x) - d >= 20 and d < 3:
        z = np.diff(x, n=d)
        if np.ptp(z) <= 1e-10:
            break
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            checks = [adfuller(z, maxlag=lag, autolag=None, regression="c") for lag in (0, 3)]
        if not np.isfinite([check[:2] for check in checks]).all():
            break
        stationarity.append(dict(d=d, p=[float(check[1]) for check in checks],
                                 statistic=[float(check[0]) for check in checks]))
        if d == 2 or min(check[1] for check in checks) < .05 or np.var(np.diff(z)) >= .9 * np.var(z):
            break
        d += 1
    candidates = {}

    def attempt(p, q):
        if (p, q) in candidates or len(x) - d < 12*(p+q):
            return
        candidates[p, q] = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", EstimationWarning)
                model = ARIMA(x, order=(p,d,q), trend="c" if d == 0 else "n").fit(
                    method="statespace", method_kwargs={"maxiter": 50})
            if model.mle_retvals.get("converged") and np.isfinite(model.aic) and np.isfinite(model.forecast(2)).all():
                candidates[p,q] = model
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            pass

    for pair in ((0,0), (1,0), (0,1), (1,1)):
        attempt(*pair)
    ranked = lambda: sorted((model.aic, pair) for pair, model in candidates.items() if model is not None)
    initial = ranked()
    if initial:
        _, (p,q) = initial[0]
        for pair in ((p+1,q), (p,q+1), (p+2,q), (p,q+2)):
            attempt(*pair)
    ordered = ranked()
    if not ordered:
        raise ValueError("Кандидаты ARIMA не сошлись.")
    _, pair = ordered[0]
    model = candidates[pair]
    p, q = pair
    spec = dict(order=[p,d,q], adf=stationarity, ar=model.arparams.tolist(), ma=model.maparams.tolist(),
                mean=float(model.params[0]*scale+center) if d == 0 else None, scale=scale, center=center,
                aic=float(model.aic), llf=float(model.llf), k=len(model.params), coefficients=model.params.tolist(),
                candidates=[dict(p=p1,q=q1,aic=float(m.aic) if m is not None else None)
                            for (p1,q1),m in candidates.items()])
    return ArimaFit(y,model,None,scale,center,spec)


def fit(name, y, period):
    if name == "arima":
        return fit_arima(y)
    if name == "naive":
        return Fit(y)
    if name == "ses":
        spec = SimpleExpSmoothing(y, initialization_method="estimated")
    elif name in ("holt", "damped_holt"):
        spec = Holt(y, damped_trend=name in DAMPED, initialization_method="estimated")
    elif name in SEASONAL and period and len(y) >= 2 * period:
        spec = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=period,
                                    damped_trend=name in DAMPED,
                                    initialization_method="estimated")
    else:
        raise ValueError("Для сезонной модели нужны два полных цикла.")
    level, trend, seasonal = spec.initial_values()
    # Damping adds a nonlinear parameter. Try both Statsmodels starts under
    # the same bounds so a poorer local solution does not depend on the target.
    candidates = []
    for grid_start in ((True, False) if name in DAMPED else (True,)):
        model = spec.fit(optimized=True, method="L-BFGS-B", use_brute=grid_start)
        if model.mle_retvals.success and np.isfinite(model.sse):
            candidates.append((model, grid_start))
    if not candidates:
        raise ValueError("Численная оптимизация не сошлась.")
    model, grid_start = min(candidates, key=lambda candidate: candidate[0].sse)
    return Fit(y, model, {"method": "L-BFGS-B", "converged": bool(model.mle_retvals.success),
                          "gridStart": grid_start, "starts": 2 if name in DAMPED else 1,
                          "iterations": int(getattr(model.mle_retvals, "nit", 0)),
                          "level": float(level), "trend": float(trend) if spec.has_trend else None,
                          "seasonal": np.asarray(seasonal).tolist()})


def validation_plan(size, period, mode, horizon):
    seasonal_min = max(2 * period, period + 5) if period else None
    warnings = []
    if mode == "holdout":
        split = 4 * size // 5
        if horizon is not None and (type(horizon) is not int or not 1 <= horizon <= size-split):
            raise ValueError(f"После отсечения 80/20 доступно {size-split} целевых периодов.")
        return [split], horizon or size - split, seasonal_min, warnings
    if mode != "rolling" or type(horizon) is not int or not 1 <= horizon <= MAX_HORIZON:
        raise ValueError("Проверьте режим и горизонт валидации.")
    first, last = max(6, size // 2), size - horizon
    if last <= first:
        raise ValueError(f"Для скользящей проверки нужны две точки отсечения. N − H = {last}, "
                         f"минимальная длина обучения {first}. Уменьшите горизонт или выберите проверку 80/20.")
    if seasonal_min is not None and seasonal_min < last:
        first = max(first, seasonal_min)
    if last - first + 1 > MAX_ORIGINS:
        warnings.append(f"Использованы последние {MAX_ORIGINS} из {last-first+1} допустимых отсечений.")
    origins = list(range(max(first,last-MAX_ORIGINS+1),last+1))
    return origins, horizon, seasonal_min, warnings


def evaluate(series, period, mode="holdout", horizon=None, progress=None, model_names=None, start=0):
    values = series.to_numpy()
    dates = dates_json(series.index)
    origins, steps, seasonal_min, warnings = validation_plan(len(values), period, mode, horizon or 1 if mode == "rolling" else horizon)
    split = origins[0]
    actual = np.concatenate([values[end:end + steps] for end in origins])
    if split-start < 6:
        raise ValueError("До общей первой точки отсечения требуется минимум 6 наблюдений. Расширьте историю.")
    train_scale = float(np.mean(np.abs(np.diff(values[start:split]))))
    seasonal_ready = seasonal_min is not None and split-start >= seasonal_min
    names = model_names or NAMES
    work = len(origins) * sum(key not in SEASONAL or seasonal_ready for key in names)
    completed = 0
    scores = []
    for key in names:
        entry = {"id": key}
        try:
            if key in SEASONAL:
                if seasonal_min is None:
                    raise ValueError("Для этой частоты сезонный период не задан.")
                if not seasonal_ready:
                    raise ValueError(f"На первой точке в обучении {split-start} наблюдений, требуется {seasonal_min}.")
            fits, predictions = [], []
            for end in origins:
                completed += 1
                if progress:
                    progress(completed, work, NAMES.get(key, key))
                try:
                    fitted = fit(key, values[start:end], period)
                except ValueError as exc:
                    raise ValueError(f"{dates[end-1]}: {exc}") from exc
                predictions.append(fitted.point(steps))
                if fitted.model is not None:
                    summary = audit(fitted, dates[start:end], period if key in SEASONAL else None, include_states=False)
                    fits.append(dict(summary, origin=dates[end-1], train=end-start))
            pred = np.concatenate(predictions)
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
                         validation=[{"date": dates[end + h], "origin": dates[end-1], "step": h+1,
                                      "actual": float(actual[j]), "point": float(pred[j]), "error": float(error[j]),
                                      "absolute": float(absolute[j]), "square": float(squares[j])}
                                     for j, (end, h) in enumerate((end, h) for end in origins for h in range(steps))],
                         fits=fits, horizon_mae=absolute.reshape(len(origins), steps).mean(axis=0).tolist())
            issues = []
            if entry["mae"] > 2 * train_scale:
                issues.append(f"MAE {entry['mae']:.4g} > 2 × {train_scale:.4g} "
                              "(среднее абсолютное приращение первого обучения).")
            if key in {"holt", "winters"}:
                for summary, end in zip(fits, origins):
                    drift = steps * abs(summary["final"]["trend"])
                    spread = float(np.quantile(values[start:end], .95) - np.quantile(values[start:end], .05))
                    if drift > spread:
                        issues.append(f"Отсечение {summary['origin']}: |H·b| = {drift:.4g} > "
                                      f"P95 − P05 обучения = {spread:.4g}. Сильная линейная экстраполяция.")
                        break
            entry["warnings"] = issues
        except (ValueError, FloatingPointError, OverflowError) as exc:
            entry["excluded"] = str(exc)
        scores.append(entry)
    winner = min((score for score in scores if "mae" in score), key=lambda score: score["mae"])
    baseline = next(score["mae"] for score in scores if score["id"] == "naive")
    for score in scores:
        if "mae" in score:
            score["skill"] = 1 - score["mae"]/baseline if baseline else None
    if len(actual) < 10:
        warnings.append(f"Проверка содержит {len(actual)} ошибок на модель (< 10). MAE может быть нестабильной.")
    return {"split": split-start, "scores": scores, "winner": winner["id"], "mode": mode,
            "horizon": steps, "origins": [dates[end-1] for end in origins], "warnings": warnings}


def audit(fitted, dates, period, include_states=True):
    y, model = fitted.values, fitted.model
    pred = fitted.fitted()
    errors = y - pred
    rows = [{"date": date, "actual": float(y[i]), "point": float(pred[i]) if np.isfinite(pred[i]) else None,
             "error": float(errors[i]) if np.isfinite(errors[i]) else None}
            for i, date in enumerate(dates)] if include_states else []
    params, initial, final = {}, {}, {"last": float(y[-1])}
    if model is not None and not isinstance(fitted, ArimaFit):
        p = model.params
        params = {"alpha": float(p["smoothing_level"])}
        initial = {"level": float(p["initial_level"])}
        final.update(level=float(model.level[-1]))
        if model.model.has_trend:
            params["beta"] = float(p["smoothing_trend"])
            initial["trend"] = float(p["initial_trend"])
            final["trend"] = float(model.trend[-1])
        if model.model.damped_trend:
            params["phi"] = float(p["damping_trend"])
        for i, row in enumerate(rows):
            row["level"] = float(model.level[i])
            if model.model.has_trend:
                row["trend"] = float(model.trend[i])
        if period:
            params["gamma"] = float(p["smoothing_seasonal"])
            initial["seasonal"] = p["initial_seasons"].tolist()
            final["seasonal"] = model.season[-period:].tolist()
            for i, row in enumerate(rows):
                row["seasonal"] = float(model.season[i])
    return {"params": params, "initial": initial, "final": final, "states": rows,
            "arima": fitted.specification if isinstance(fitted, ArimaFit) else None,
            "sse": float(np.nansum(errors ** 2)), "period": period, "optimization": fitted.optimization}


def forecast_warnings(series, key, score, comparison, components, points, dates, diagnostics, bounds):
    y = series.to_numpy()
    n, h = len(y), len(points)
    warnings = []
    spread = float(np.quantile(y, .95) - np.quantile(y, .05))
    drift = abs(components[-1]["trend"])
    if key in {"holt", "winters"} and drift > spread:
        warnings.append(f"Чрезмерная линейная экстраполяция: |h·b| = {drift:.4g} > P95 − P05 истории = {spread:.4g}.")
    mae = score["mae"]
    typical = float(np.mean(np.abs(np.diff(y[:comparison["split"]]))))
    if mae > 2 * typical:
        warnings.append(f"Большая проверочная ошибка: MAE = {mae:.4g} > 2 × {typical:.4g}, "
                        "где последнее число — среднее |yₜ − yₜ₋₁| первого обучения.")
    if diagnostics and diagnostics["p"] < .05:
        warnings.append(f"Автокорреляция остатков: ориентировочное p Льюнга — Бокса = {diagnostics['p']:.4g} < 0,05. "
                        "Независимая выборка ошибок может искажать покрытие интервала.")
    if h > comparison["horizon"] or 2 * h > n:
        warnings.append(f"Длинный горизонт: H = {h}, H проверки = {comparison['horizon']}, N/2 = {n/2:g}. "
                        "Неопределённость может накапливаться. Критерий предупреждения: H > H проверки или H > N/2.")
    if n < 20:
        warnings.append(f"Короткая история: N = {n} < 20. Оценки состояний и ошибок могут быть нестабильными.")
    lower, upper = bounds or (None, None)
    outside = np.flatnonzero((points < (-np.inf if lower is None else lower)) |
                             (points > (np.inf if upper is None else upper)))
    if len(outside):
        i = outside[0]
        warnings.append(f"За допустимыми границами: ŷ < {lower if lower is not None else '−∞'} или "
                        f"ŷ > {upper if upper is not None else '+∞'}. Нарушений {len(outside)}, "
                        f"первое {dates[i]} (ŷ = {points[i]:.4g}).")
    if n >= 20:
        width = min(12, n // 4)
        change = np.diff(y)
        detrended = y - np.median(change) * np.arange(n)
        windows = np.lib.stride_tricks.sliding_window_view(detrended, width)
        medians = np.median(windows, axis=1)
        shifts = np.abs(medians[width:] - medians[:-width])
        limit = 3 * float(np.median(np.abs(change))) + 1e-10 * float(np.max(np.abs(y)))
        i = int(np.argmax(shifts))
        if shifts[i] > limit:
            warnings.append(f"Возможное изменение режима около {dates_json(series.index[i+width:i+width+1])[0]}: "
                            f"разность медиан соседних окон по {width} точек после вычитания "
                            f"медианного наклона равна {shifts[i]:.4g} > порога {limit:.4g} "
                            "(3 медианы абсолютных приращений плюс численный допуск). Это эвристика, "
                            "на неё могут влиять сезонность и плавные изменения тренда.")
    base = next(s["mae"] for s in comparison["scores"] if s["id"] == "naive")
    if key == "naive":
        warnings.append(f"Наивный ориентир: MAE = {base:.4g}. "
                        + ("Автовыбор не нашёл меньшей MAE." if comparison["winner"] == "naive"
                           else "В сравнении есть модель с меньшей MAE."))
    elif mae >= base:
        warnings.append(f"Преимущества по MAE нет: {mae:.4g} ≥ MAE наивной модели {base:.4g}.")
    return warnings


def forecast_end(series, offset, horizon):
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError("Горизонт вне допустимого диапазона.")
    return dates_json([series.index[-1] + horizon * offset])[0]


def history_window(series, params):
    dates = dates_json(series.index)
    mode = params.get("trainingPreset") or "all"
    first, last = "", ""
    if mode in ("3", "5", "10"):
        first = (series.index[-1] - pd.DateOffset(years=int(mode))).date().isoformat()
    elif mode == "custom":
        first, last = params.get("trainingFrom") or "", params.get("trainingTo") or ""
        if not first or not last or first > last:
            raise ValueError("Укажите допустимое начало и окончание истории.")
    elif mode != "all":
        raise ValueError("Неизвестный обучающий период.")
    start = next((i for i,date in enumerate(dates) if date[:10] >= first),len(dates))
    end = next((i for i,date in enumerate(dates) if last and date[:10] > last),len(dates))
    if end-start < 8:
        raise ValueError("В выбранной истории требуется минимум 8 наблюдений.")
    return start,end


def compare_window(series, offset, period, params, cached=None, progress=None):
    start,end = history_window(series,params)
    mode = params.get("validationMode","holdout")
    horizon = params.get("validationHorizon") or (1 if mode == "rolling" else None)
    key = [mode,horizon,start,end]
    if cached and cached.get("key") == key:
        return cached,series.iloc[start:end]
    selected = series.iloc[start:end]
    comparison = evaluate(series.iloc[:end],period,mode,horizon,progress,start=start)
    comparison.update(key=key, training=dict(start=dates_json(selected.index[:1])[0],
        end=dates_json(selected.index[-1:])[0], count=len(selected), excluded=len(series)-len(selected),
        preset=params.get("trainingPreset") or "all"))
    if start or end != len(series):
        from .data import describe
        comparison["analysis"] = describe(selected,offset,period)
    return comparison,selected


def forecast(series, offset, period, comparison, horizon, confidence, choice="auto", seed=42, bounds=None,
             residual_window="all", residual_from="", residual_to=""):
    key = comparison["winner"] if choice == "auto" else choice
    score = next(item for item in comparison["scores"] if item["id"] == key)
    if "excluded" in score:
        raise ValueError(score["excluded"])
    fitted = fit(key, series.to_numpy(), period)
    points = fitted.point(horizon)
    details = audit(fitted, dates_json(series.index), period if key in SEASONAL else None)
    if isinstance(fitted, ArimaFit):
        prediction = fitted.model.get_forecast(horizon)
        limits = np.asarray(prediction.conf_int(alpha=1-confidence)) * fitted.scale + fitted.center
        if not np.isfinite(limits).all() or not np.isfinite(points).all():
            raise ValueError("ARIMA вернула нечисловой прогноз.")
        dates = dates_json(pd.date_range(series.index[-1], periods=horizon+1, freq=offset)[1:])
        se = (np.asarray(prediction.se_mean)*fitted.scale).tolist()
        errors = [row["error"] for row in details["states"] if row["error"] is not None]
        components = [dict(step=i,base=float(point),trend=0.,seasonal=0.) for i,point in enumerate(points,1)]
        return dict(model=key, reason="ARIMA обучена на выбранной истории.", mae=score["mae"], confidence=confidence,
                    seed=seed, horizon=horizon, warnings=forecast_warnings(series,key,score,comparison,components,points,dates,None,bounds),
                    forecast=[dict(date=date,point=float(point),lower=float(lo),upper=float(hi))
                              for date,point,(lo,hi) in zip(dates,points,limits)],
                    details=dict(details, components=components, standard_errors=se, centered=[], paths=0,
                                 residual_mean=float(np.mean(errors)), quantiles=[(1-confidence)/2,(1+confidence)/2])), None
    rows = [(i, row) for i, row in enumerate(details["states"]) if row["error"] is not None]
    all_errors = np.array([row["error"] for _, row in rows])
    if residual_window in ("24", "36", "60"):
        size = int(residual_window)
        if len(rows) < size:
            raise ValueError(f"Для окна требуется {size} одношаговых остатков.")
        rows = rows[-size:]
    elif residual_window == "custom":
        if not residual_from or not residual_to or residual_from > residual_to:
            raise ValueError("Укажите начало и конец диапазона остатков.")
        rows = [(i, row) for i, row in rows if residual_from <= row["date"][:10] <= residual_to]
        if len(rows) < 24:
            raise ValueError("В выбранном диапазоне требуется не менее 24 одношаговых остатков.")
    elif residual_window != "all":
        raise ValueError("Выберите источник остатков.")
    errors = np.array([row["error"] for _, row in rows])
    mean = float(errors.mean())
    residuals = errors - mean
    diagnostics = None
    if len(all_errors) >= 15 and np.ptp(all_errors) > 0:
        lag = min(10, len(all_errors)//5)
        lb = acorr_ljungbox(all_errors, lags=[lag]).iloc[0]
        centered_all = all_errors - all_errors.mean()
        diagnostics = {"acf": acf(all_errors, nlags=min(40, len(all_errors)-1)).tolist(), "lag": lag,
                       "q": float(lb.lb_stat), "p": float(lb.lb_pvalue),
                       "count": len(all_errors), "cross": float(np.dot(centered_all[1:],centered_all[:-1])),
                       "total": float(np.dot(centered_all,centered_all))}
    rng = np.random.default_rng(seed)
    simulations = fitted.simulations(rng.choice(residuals, size=(horizon, PATHS), replace=True))
    if not np.isfinite(simulations).all() or not np.isfinite(points).all():
        raise ValueError("Получены нечисловые результаты. Проверьте масштаб ряда.")
    quantiles = [(1 - confidence) / 2, (1 + confidence) / 2]
    low, high = np.quantile(simulations, quantiles, axis=1)
    fractional_ranks = np.asarray(quantiles) * (PATHS - 1)
    left = np.floor(fractional_ranks).astype(int)
    right = np.ceil(fractional_ranks).astype(int)
    neighbor_indices = np.unique(np.r_[left, right])
    partition = (np.partition(path, neighbor_indices) for path in simulations)
    quantile_neighbors = [[
        {"leftRank": int(a) + 1, "rightRank": int(b) + 1, "weight": float(rank-a),
         "left": float(path[a]), "right": float(path[b])}
        for a,b,rank in zip(left,right,fractional_ranks)
    ] for path in partition]
    dates = dates_json(pd.date_range(series.index[-1], periods=horizon + 1, freq=offset)[1:])
    final = details["final"]
    factors = np.cumprod(np.full(horizon, details["params"].get("phi", 1.0))).cumsum()
    components = [{"step": h, "base": final.get("level", final["last"]), "factor": float(factor),
                   "trend": float(factor * final.get("trend", 0.0)),
                   "seasonal": final["seasonal"][(h - 1) % period] if key in SEASONAL else 0.0}
                  for h, factor in enumerate(factors, 1)]
    warnings = forecast_warnings(series, key, score, comparison, components, points, dates, diagnostics, bounds)
    span = float(np.ptp(series.to_numpy()))
    widest = float(np.max(high-low))
    if widest > span:
        warnings.insert(0, f"Высокая неопределённость. Максимальная ширина интервала {widest:.4g} "
                           f"превышает размах исторических значений {span:.4g}.")
    result = {
        "model": key, "reason": ("Минимальная MAE на проверочной выборке. Модель переобучена на всём ряде."
                                if choice == "auto" else "Модель выбрана вручную и обучена на всём ряде."),
        "mae": score["mae"], "confidence": confidence, "seed": seed, "horizon": horizon,
        "warnings": warnings,
        "forecast": [{"date": date, "point": p, "lower": lo, "upper": hi}
                     for date, p, lo, hi in zip(dates, points.tolist(), low.tolist(), high.tolist())],
        "details": {**details, "components": components, "residual_mean": mean,
                    "residual_sum": float(errors.sum()),
                    "centered": residuals.tolist(), "quantiles": quantiles, "paths": PATHS,
                    "residual_indices": [i for i, _ in rows],
                    "residual_sample": {"source": residual_window, "start": rows[0][1]["date"],
                                        "end": rows[-1][1]["date"], "count": len(rows),
                                        "requestedStart": residual_from, "requestedEnd": residual_to,
                                        "std": float(errors.std(ddof=1)), "variance": float(errors.var(ddof=1)),
                                        "min": float(errors.min()), "max": float(errors.max()),
                                        "quantiles": np.quantile(errors, [.025, .5, .975]).tolist()},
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

