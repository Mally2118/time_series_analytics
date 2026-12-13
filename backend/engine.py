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
MODELS = {name: NAMES[name] for name in ("naive","damped_holt","winters")}
MODELS["arima"] = "Адаптивная ARIMA/SARIMA"
SEASONAL = {"winters", "damped_winters"}
DAMPED = {"damped_holt", "damped_winters"}
MAX_ORIGINS = 6
PATHS = 5000
MAX_HORIZON = 2000
MAX_WALK_ORIGINS = 120
REFIT_EVERY = 12
WINDOWS = (24, 36, 60, 120)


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


def smoothing_spec(name, y, period):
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
    return spec


def fit(name, y, period):
    if name == "arima":
        return fit_arima(y)
    if name == "naive":
        return Fit(y)
    spec = smoothing_spec(name, y, period)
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


class SmoothingState:
    """Fixed-parameter recursion shared by expanding and finite-window updates."""

    def __init__(self, fitted, initial=None):
        model = fitted.model
        self.level = float(fitted.values[-1])
        self.trend, self.season = 0., np.empty(0)
        self.alpha, self.beta, self.gamma, self.phi = 1., 0., 0., 1.
        if model is not None:
            p = model.params
            self.alpha = p["smoothing_level"]
            self.beta = p["smoothing_trend"] if model.model.has_trend else 0.
            self.gamma = p["smoothing_seasonal"] if model.model.has_seasonal else 0.
            self.phi = p["damping_trend"] if model.model.damped_trend else 1.
            period = model.model.seasonal_periods
            self.level = model.level[-1]
            self.trend = model.trend[-1] if model.model.has_trend else 0.
            self.season = model.season[-period:].copy() if period else np.empty(0)
        if initial is not None:
            level, trend, season = initial
            self.level, self.trend = level, trend if trend is not None else 0.
            self.season = np.array(season if season is not None else [], dtype=float)

    def update(self, observation):
        self.trend *= self.phi
        self.level += self.trend
        seasonal = self.season[0] if self.season.size else 0.
        error = observation - self.level - seasonal
        self.level += self.alpha * error
        self.trend += self.alpha * self.beta * error
        if self.season.size:
            self.season = np.roll(self.season,-1)
            self.season[-1] = seasonal + self.gamma * error

    def point(self, horizon):
        weights = np.cumprod(np.full(horizon,self.phi)).cumsum()
        return self.level + self.trend*weights + np.resize(self.season,horizon)


def minimum_history(name, period):
    if name in SEASONAL:
        if not period:
            raise ValueError("Для этой частоты сезонный период не задан.")
        return max(2*period,period+5)
    return 12 if name == "arima" else 6


def history_grid(name, values, start, origins, steps, period, window=None, adaptive=False, notify=None,
                 fitter=None, refit_every=REFIT_EVERY):
    """Every origin consumes the prefix strictly before that origin."""
    first = max(start, origins[0]-window) if window else start
    needed = minimum_history(name,period)
    if origins[0]-first < needed:
        raise ValueError(f"До первого отсечения требуется {needed} наблюдений.")
    estimates, predictions = [], []
    previous, base = origins[0], None
    state, arima = None, None
    last_refit = previous
    for i,end in enumerate(origins):
        if notify:
            notify()
        left = max(start,end-window) if window else start
        history = values[left:end]
        if i == 0 or not adaptive or end-last_refit >= refit_every:
            last_refit = end
            try:
                new_fit = fitter(history) if fitter else fit(name,history,period)
            except ValueError:
                if base is None or not adaptive:
                    raise
            else:
                base = new_fit
                estimates.append((end,left,base))
                if not adaptive:
                    predictions.append(base.point(steps))
                    continue
                if isinstance(base, ArimaFit):
                    arima = base.model
                else:
                    state = SmoothingState(base)
                previous = end
        if end != previous:
            if isinstance(base, ArimaFit):
                to_state = getattr(base,"to_state",lambda x:(x-base.center)/base.scale)
                if window:
                    spec = base.model.model.clone(to_state(history))
                    arima = spec.filter(base.specification["coefficients"])
                else:
                    arima = arima.extend(to_state(values[previous:end]))
            elif window and base.model is not None:
                initial = smoothing_spec(name,history,period).initial_values()
                state = SmoothingState(base,initial)
                for observation in history:
                    state.update(observation)
            else:
                for observation in values[previous:end]:
                    state.update(observation)
        if isinstance(base, ArimaFit):
            restore = getattr(base,"from_state",lambda x:np.asarray(x)*base.scale+base.center)
            predictions.append(restore(arima.forecast(steps)))
        else:
            predictions.append(state.point(steps))
        previous = end
    return np.asarray(predictions), estimates


def inner_window(name, values, start, stop, steps, period, windows=WINDOWS):
    needed = minimum_history(name,period)
    steps = min(steps,6,stop-start-needed-3)
    if steps<1:
        raise ValueError(f"Для подбора окна нужны минимум {needed+4} наблюдений до первой внешней проверки.")
    origins = list(range(stop-steps-3,stop-steps+1))
    if origins[0]-start < needed:
        raise ValueError(f"Для подбора окна нужны {needed+steps+3} наблюдений до первой внешней проверки.")
    actual = np.stack([values[end:end+steps] for end in origins])
    candidates = []
    for size in (None, *[n for n in windows if needed <= n < origins[0]-start]):
        try:
            points, _ = history_grid(name,values,start,origins,steps,period,size,adaptive=True)
            error = float(np.mean(np.abs(actual-points)))
            if np.isfinite(error):
                candidates.append(dict(window=size,mae=error,horizon=steps))
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            continue
    if not candidates:
        raise ValueError("Внутренний подбор окна не дал допустимой модели.")
    selected = min(candidates,key=lambda row:row["mae"])
    return selected["window"], candidates


def evaluate_predictions(actual, points, values, dates, origins, steps, missing=()):
    predicted = np.ravel(points)
    last_known = np.maximum.accumulate([i if i not in missing else -1 for i in range(len(values))])
    anchors = np.repeat(values[last_known[np.asarray(origins)-1]],steps)
    pairs = [(end,h) for end in origins for h in range(steps)]
    keep = np.array([end+h not in missing for end,h in pairs])
    if not keep.any():
        raise ValueError("На проверочном отрезке отсутствуют исходные факты.")
    actual,predicted,anchors = actual[keep],predicted[keep],anchors[keep]
    error = actual-predicted
    if not np.isfinite(error).all():
        raise ValueError("Получен некорректный проверочный прогноз.")
    absolute, squares = np.abs(error), error**2
    mse = float(squares.mean())
    with np.errstate(over="ignore"):
        relative = absolute / np.abs(actual) if np.all(actual != 0) else None
        mape = float(np.mean(relative)*100) if relative is not None else None
    direction = np.sign(actual-anchors)==np.sign(predicted-anchors)
    error_grid = np.full(len(keep),np.nan)
    error_grid[keep] = error
    error_grid = error_grid.reshape(-1,steps)
    hit_grid = np.full(len(keep),np.nan)
    hit_grid[keep] = direction
    hit_grid = hit_grid.reshape(-1,steps)
    counts = keep.reshape(-1,steps).sum(axis=0)
    changes = np.abs(actual-anchors)
    threshold = float(np.quantile(changes,.9))
    large = (changes >= threshold) & (changes > 0)
    centered = error_grid-np.nansum(error_grid,axis=0)/np.maximum(1,counts)
    total = np.nansum(centered**2,axis=0)
    lag_one = np.divide(np.nansum(centered[:-1]*centered[1:],axis=0),total,
                        out=np.full(steps,np.nan),where=total>0)
    return dict(mae=float(absolute.mean()),mse=mse,rmse=float(np.sqrt(mse)),
                mape=mape if mape is None or np.isfinite(mape) else None, da=float(100*direction.mean()),
                bias=float(error.mean()), lag1=[float(x) if np.isfinite(x) and len(origins)>=3 else None for x in lag_one],
                large_count=int(large.sum()),large_mae=float(absolute[large].mean()) if large.any() else None,
                large_threshold=threshold,absolute_sum=float(absolute.sum()),square_sum=float(squares.sum()),
                relative_sum=float(relative.sum()) if mape is not None and np.isfinite(mape) else None,
                validation=[dict(date=dates[end+h],origin=dates[end-1],step=h+1,last=float(anchors[j]),
                    actual=float(actual[j]),point=float(predicted[j]),error=float(error[j]),absolute=float(absolute[j]),
                    square=float(squares[j]),direction=bool(direction[j]))
                    for j,(end,h) in enumerate(pair for pair,valid in zip(pairs,keep) if valid)],
                horizon_mae=[float(v/k) if k else None for v,k in zip(np.nansum(abs(error_grid),axis=0),counts)],
                horizon_da=[float(100*v/k) if k else None for v,k in zip(np.nansum(hit_grid,axis=0),counts)])


def validation_plan(size, period, mode, horizon, modern=False):
    seasonal_min = max(2 * period, period + 5) if period else None
    warnings = []
    if mode == "holdout":
        split = 4 * size // 5
        if horizon is not None and (type(horizon) is not int or not 1 <= horizon <= size-split):
            raise ValueError(f"После отсечения 80/20 доступно {size-split} целевых периодов.")
        return [split], horizon or size - split, seasonal_min, warnings
    if mode == "walk":
        if type(horizon) is not int or horizon not in (1,3,6,12,24):
            raise ValueError("Для последовательной проверки выберите 1, 3, 6, 12 или 24 шага.")
        last = size-horizon
        first = max(4*size//5,6) if modern else max(min(4*size//5,last-3),6)
        if last < first:
            raise ValueError("Недостаточно данных для указанного горизонта.")
        if not modern and last-first+1 > MAX_WALK_ORIGINS:
            first = last-MAX_WALK_ORIGINS+1
            warnings.append(f"Взяты последние {MAX_WALK_ORIGINS} последовательных отсечений.")
        return list(range(first,last+1)),horizon,seasonal_min,warnings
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


def ensemble_weights(matrix, actual):
    from scipy.optimize import linprog
    from scipy.sparse import eye, hstack, vstack

    # Optimize the mean absolute deviation through its linear epigraph.
    scale = max(float(np.max(np.abs(matrix-actual[:,None]))), np.finfo(float).tiny)
    errors = (matrix-actual[:,None])/scale
    n,k = errors.shape
    identity = eye(n,format="csr")
    constraints = vstack([hstack([errors,-identity]),hstack([-errors,-identity])],format="csr")
    result = linprog(np.r_[np.zeros(k),np.ones(n)/n], A_ub=constraints, b_ub=np.zeros(2*n),
                     A_eq=[np.r_[np.ones(k),np.zeros(n)]], b_eq=[1.],bounds=(0,None),method="highs")
    if not result.success:
        raise ValueError("Не удалось оценить веса ансамбля.")
    weights = np.maximum(0., result.x[:k])
    return weights / weights.sum()


def validate_ensemble(scores, values, start, origins, steps, dates, period, adaptive):
    depth = min(steps,24)
    end = origins[0]-depth
    calibration = list(range(end-7,end+1))
    matrices, members = [], []
    for score in scores:
        if "window" not in score:
            continue
        name,window = score["id"],score.get("window")
        if window and calibration[0]-start < window:
            continue
        try:
            grid, _ = history_grid(name,values,start,calibration,depth,period,window,adaptive)
            if np.isfinite(grid).all():
                matrices.append(grid.ravel())
                members.append(score)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            continue
    if len(members)<2:
        raise ValueError("Для ансамбля нужны две применимые модели на восьми внутренних отсечениях.")
    actual = np.concatenate([values[end:end+depth] for end in calibration])
    weights = ensemble_weights(np.column_stack(matrices),actual)
    active = [(score,weight) for score,weight in zip(members,weights) if weight>0]
    if any("validation" not in score for score,_ in active):
        raise ValueError("Компонент с положительным внутренним весом неприменим на внешней проверке.")
    points = np.column_stack([[row["point"] for row in score["validation"]] for score,_ in active]) @ np.array([w for _,w in active])
    outer = np.concatenate([values[end:end+steps] for end in origins])
    result = evaluate_predictions(outer,points,values,dates,origins,steps)
    baseline = next((s.get("mae") for s in scores if s["id"]=="naive"),None)
    result.update(id="ensemble",weights=[dict(id=s["id"],weight=float(w),window=s.get("window")) for s,w in zip(members,weights)],
                  skill=1-result["mae"]/baseline if baseline else None,
                  calibration=dict(origins=len(calibration),horizon=depth,end=dates[origins[0]-1]))
    return result


def evaluate(series, period, mode="holdout", horizon=None, progress=None, model_names=None,
             start=0, window=None, ensemble=False, origins_override=None, economics=None):
    values = series.to_numpy()
    dates = dates_json(series.index)
    if origins_override is None:
        modern = economics is not None
        available = len(values)-start if modern else len(values)
        origins,steps,seasonal_min,warnings = validation_plan(
            available,period,mode,(horizon or 1) if mode in ("rolling","walk") else horizon,modern)
        if modern:
            origins = [end+start for end in origins]
    else:
        origins,steps = origins_override,horizon
        seasonal_min,warnings = max(2*period,period+5) if period else None,[]
    restored = {r["date"]:r for r in series.attrs.get("repairs",[])}
    missing = {i for i,date in enumerate(dates) if date in restored}
    if missing:
        # Manual estimates have no recorded publication date.
        values = values.copy()
        for i in sorted(missing):
            if restored[dates[i]]["method"]=="manual":
                values[i] = restored[dates[i]]["left"]
        origins = [end for end in origins if any(end+h not in missing for h in range(steps))]
        if not origins:
            raise ValueError("Нет проверочных дат с исходным фактом. Измените диапазон или режим.")
        warnings.append("Ошибки рассчитаны только по исходным фактам. До появления правой границы пропуска и вместо ручных оценок при проверке используется последний известный факт.")
    split = origins[0]
    # Keep inner tuning and its validation targets on a fully observed block.
    tune_start,tune_stop = start,split
    if missing:
        boundaries = [start-1,*sorted(i for i in missing if start<=i<split),split]
        blocks = [(a+1,b) for a,b in zip(boundaries,boundaries[1:]) if b>a+1]
        tune_start,tune_stop = max(blocks,key=lambda pair:(pair[1]-pair[0]>=max(40,3*(period or 1)),pair[1]-pair[0],pair[1]))
        if tune_start!=start or tune_stop!=split:
            warnings.append(f"Внутренний подбор на непрерывном участке {dates[tune_start]} — {dates[tune_stop-1]}.")
    actual = np.concatenate([values[end:end+steps] for end in origins])
    if split-start < 6:
        raise ValueError("До общей первой точки отсечения требуется минимум 6 наблюдений. Расширьте историю.")
    observed = [i for i in range(start,split) if i not in missing]
    if len(observed)<6:
        raise ValueError("Для первой оценки требуется минимум шесть исходных фактов.")
    train_scale = float(np.mean(np.abs(np.diff(values[observed]))))
    names = model_names or (MODELS if economics is not None else NAMES)
    adaptive = mode == "walk"
    work = len(origins) * sum(key not in SEASONAL or (seasonal_min is not None and split-start>=seasonal_min) for key in names)
    completed = 0
    scores = []
    for key in names:
        entry = {"id": key}
        try:
            def notify():
                nonlocal completed
                completed += 1
                if progress:
                    progress(completed,work,NAMES.get(key,key))

            candidates = []
            size = window
            refit_every = max(REFIT_EVERY,(len(origins)+11)//12) if economics is not None else REFIT_EVERY

            def replay(size,callback,fitter=None):
                # Restart at the boundary of each open gap. A later observed
                # endpoint may revise training history, never an issued forecast.
                grids,estimates = [],[]
                first = 0
                while first<len(origins):
                    end = origins[first]
                    pending = end-1 in missing
                    stop = first+1
                    while stop<len(origins) and ((origins[stop]-1 in missing)==pending):
                        if pending and origins[stop]!=origins[stop-1]+1:
                            break
                        stop += 1
                    history = values
                    if pending:
                        history = values.copy()
                        previous = end-1
                        while previous in missing:
                            previous -= 1
                        history[previous+1:origins[stop-1]] = values[previous]
                    grid,fits = history_grid(key,history,start,origins[first:stop],steps,period,size,adaptive,
                                             callback,fitter=fitter,refit_every=refit_every)
                    grids.append(grid)
                    estimates.extend(fits)
                    first = stop
                return np.concatenate(grids),estimates
            if economics is not None and key == "arima":
                from .econometric import calibrate
                if progress:
                    progress(completed+1,work,MODELS[key]+" · внутренняя проверка")
                form,selection,members,bias,candidates,calibration = calibrate(
                    values,tune_start,tune_stop,steps,period,economics.get("indicator",""),window,history_grid,
                    economics.get("combination",True),economics.get("correction",True),economics.get("transform"))
                grids,estimates = [],[]
                weights = []
                for i,member in enumerate(members):
                    grid,fits = replay(member["window"],notify if i==0 else None,form.fit)
                    grids.append(grid)
                    weights.append(member["weight"])
                    if not estimates:
                        estimates = fits
                pred = np.tensordot(weights,np.asarray(grids),axes=1)+bias
                size = max(members,key=lambda member:member["weight"])["window"]
                entry.update(econometric=dict(selection,transform=form.transform,order=list(form.order),
                    seasonal=list(form.seasonal),members=members,bias=bias,calibration=calibration,refitEvery=refit_every))
            else:
                if window == "auto" and key != "naive":
                    if progress:
                        progress(completed+1,work,NAMES.get(key,key)+" · подбор окна")
                    if economics is None:
                        size,candidates = inner_window(key,values,tune_start,tune_stop,steps,period)
                    else:
                        from .econometric import windows_for
                        try:
                            size,candidates = inner_window(key,values,tune_start,tune_stop,steps,period,windows_for(period))
                        except ValueError:
                            size = None
                elif window == "auto":
                    size = None
                pred, estimates = replay(size,notify)
            if not np.isfinite(pred).all():
                raise ValueError("Модель вернула нечисловые значения.")
            entry["window"] = size
            fits = [dict(audit(model,dates[left:end],period if key in SEASONAL else None,include_states=False),
                         origin=dates[end-1],train=end-left)
                    for end,left,model in estimates if model.model is not None]
            entry.update(evaluate_predictions(actual,pred,values,dates,origins,steps,missing),
                         fits=fits,window=size,window_candidates=candidates,refits=len(estimates))
            issues = []
            if entry["mae"] > 2*train_scale:
                issues.append(f"MAE {entry['mae']:.4g} > 2 × {train_scale:.4g} (среднее абсолютное приращение первого обучения).")
            if key in {"holt","winters"} and fits:
                for summary,(end,left,estimate) in zip(fits,estimates):
                    drift = steps * abs(summary["final"]["trend"])
                    spread = float(np.quantile(estimate.values,.95)-np.quantile(estimate.values,.05))
                    if drift > spread:
                        issues.append(f"Отсечение {summary['origin']}: |H·b| = {drift:.4g} > P95 − P05 обучения = {spread:.4g}. Сильная линейная экстраполяция.")
                        break
            entry["warnings"] = issues
        except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError) as exc:
            entry["excluded"] = str(exc)
        scores.append(entry)
    applicable = [s for s in scores if "mae" in s]
    if not applicable:
        raise ValueError("Модели неприменимы на выбранном окне. Увеличьте объём обучения.")
    winner = min(applicable,key=lambda score:score["mae"])
    baseline = next((score.get("mae") for score in scores if score["id"]=="naive"),None)
    for score in applicable:
        score["skill"] = 1-score["mae"]/baseline if baseline else None
    if len(actual)<10:
        warnings.append(f"Проверка содержит {len(actual)} ошибок на модель (< 10). MAE может быть нестабильной.")
    combined = None
    if ensemble and not missing:
        if progress:
            progress(work,work,"Ансамбль · внутренняя проверка")
        try:
            combined = validate_ensemble(scores,values,start,origins,steps,dates,period,adaptive)
        except (ValueError,RuntimeError) as exc:
            combined = dict(id="ensemble",excluded=str(exc))
    return dict(split=split-start,scores=scores,winner=winner["id"],mode=mode,horizon=steps,train_scale=train_scale,
                origins=[dates[end-1] for end in origins],warnings=warnings,ensemble=combined)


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
    typical = comparison.get("train_scale")
    if typical is None:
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


def compare_window(series, offset, period, params, cached=None, progress=None, economics=None):
    start,end = history_window(series,params)
    repaired_dates = {r["date"] for r in series.attrs.get("repairs",[])}
    if repaired_dates.intersection(dates_json(series.index[[start,end-1]])):
        raise ValueError("Для границ истории выберите даты исходных наблюдений.")
    mode = params.get("validationMode","walk" if economics is not None else "holdout")
    horizon = params.get("validationHorizon") or (1 if mode in ("rolling","walk") else None)
    window = params.get("learningWindow","auto" if economics is not None else None)
    if economics is not None and params.get("trainingPreset") == "custom" and window == "auto":
        window = None
    requested = params.get("horizon")
    if economics is not None and params.get("model") == "auto" and requested:
        count = end-start
        available = count-max(6,count//2)
        if requested == 1:
            mode,horizon = "walk",1
        elif available >= 3:
            mode,horizon = "rolling",min(requested,available-1)
    if window not in (None,"auto") and (type(window) is not int or not 6 <= window <= 10000):
        raise ValueError("Размер скользящего окна должен быть от 6 до 10000 наблюдений.")
    if type(window) is int:
        modern = economics is not None
        origins,_,_,_ = validation_plan(end-start if modern else end,period,mode,horizon,modern)
        if origins[0]-(0 if modern else start) < window:
            raise ValueError("До первого отсечения меньше наблюдений, чем в выбранном окне.")
    ensemble = economics is None and bool(params.get("ensemble") or params.get("model")=="ensemble")
    key = [mode,horizon,start,end,window,ensemble]
    if economics is not None:
        key.append("economy-v2")
    if cached and cached.get("key") == key:
        return cached,series.iloc[start:end]
    selected = series.iloc[start:end]
    comparison = evaluate(series.iloc[:end],period,mode,horizon,progress,start=start,window=window,
                          ensemble=ensemble,economics=economics)
    comparison.update(key=key, training=dict(start=dates_json(selected.index[:1])[0],
        end=dates_json(selected.index[-1:])[0], count=len(selected), excluded=len(series)-len(selected),
        preset=params.get("trainingPreset") or "all"))
    if start or end != len(series):
        from .data import describe
        comparison["analysis"] = describe(selected,offset,period)
    return comparison,selected


def residual_diagnostics(errors):
    centered = errors-errors.mean()
    if len(errors)<15 or not np.ptp(errors):
        return None
    lag = min(10,len(errors)//5)
    lb = acorr_ljungbox(errors,lags=[lag]).iloc[0]
    return dict(acf=acf(errors,nlags=min(40,len(errors)-1)).tolist(),lag=lag,q=float(lb.lb_stat),
                p=float(lb.lb_pvalue),count=len(errors),cross=float(np.dot(centered[1:],centered[:-1])),
                total=float(np.dot(centered,centered)))


def forecast_ensemble(series, offset, period, comparison, horizon, confidence, seed, bounds=None):
    combined = comparison.get("ensemble") or {}
    if "weights" not in combined:
        raise ValueError(combined.get("excluded","Сначала включите проверку ансамбля."))
    values = series.to_numpy()
    members = [member for member in combined["weights"] if member["weight"]>0]
    floor = max(max(minimum_history(member["id"],period),member["window"] or 0) for member in members)
    last = len(values)-horizon
    origins = list(range(max(last-19,floor),last+1))
    if len(origins)<8:
        raise ValueError("Для интервала ансамбля нужны минимум 8 завершённых исторических прогнозов. Уменьшите будущий горизонт.")
    member_points, histories = [], []
    for member in members:
        name,window = member["id"],member["window"]
        member_points.append(fit(name,values[-window:] if window else values,period).point(horizon))
        grid,_ = history_grid(name,values,0,origins,horizon,period,window,adaptive=True)
        histories.append(grid)
    weights = np.array([member["weight"] for member in members])
    points = weights @ np.asarray(member_points)
    actual = np.stack([values[end:end+horizon] for end in origins])
    errors = actual-np.tensordot(weights,np.asarray(histories),axes=1)
    if not np.isfinite(errors).all() or not np.isfinite(points).all():
        raise ValueError("Ансамбль вернул нечисловые значения.")
    quantiles = [(1-confidence)/2,(1+confidence)/2]
    lo,hi = points+np.quantile(errors,quantiles,axis=0)
    dates = dates_json(pd.date_range(series.index[-1],periods=horizon+1,freq=offset)[1:])
    reason = "Взвешенный прогноз. Веса обучены до внешней проверки."
    issues = forecast_warnings(series,"ensemble",combined,comparison,[dict(trend=0.)],points,dates,None,bounds)
    issues.append("Эмпирический интервал опирается на ограниченное число перекрывающихся исторических прогнозов.")
    return dict(model="ensemble",reason=reason,mae=combined["mae"],confidence=confidence,seed=seed,
                horizon=horizon,warnings=issues,
                forecast=[dict(date=date,point=float(point),lower=float(lower),upper=float(upper))
                          for date,point,lower,upper in zip(dates,points,lo,hi)],
                details=dict(params={},initial={},final=dict(last=float(values[-1])),states=[],sse=0,period=None,
                             components=[],centered=[],residual_mean=0,quantiles=quantiles,paths=0,
                             ensemble=dict(members=[dict(member,points=p.tolist()) for member,p in zip(members,member_points)],
                                           count=len(origins),start=dates_json(series.index[origins[0]-1:origins[0]])[0],
                                           end=dates_json(series.index[origins[-1]-1:origins[-1]])[0]))),None


def mark_repairs(details,series):
    methods = {r["date"]:r["method"] for r in series.attrs.get("repairs",[])}
    for row in details["states"]:
        if row["date"] in methods:
            row["repair"] = methods[row["date"]]


def forecast_economic(series,offset,period,comparison,score,horizon,confidence,seed,bounds):
    from .econometric import ERRORS, Specification

    calibration = score["econometric"]
    form = Specification(calibration["transform"],tuple(calibration["order"]),tuple(calibration["seasonal"]))
    values = series.to_numpy()
    members = calibration["members"]
    bias = calibration["bias"]
    quantiles = [(1-confidence)/2,(1+confidence)/2]
    warning = ""

    def estimate(member):
        size = member["window"]
        fitted = form.fit(values[-size:] if size else values)
        return fitted,fitted.point(horizon)

    interval_method = "state-space"
    interval_count = 0
    try:
        estimates = [estimate(member) for member in members]
        if len(members)>1:
            floor = max(3*form.seasonal[-1], 12, *(member["window"] or 0 for member in members))
            last = len(values)-horizon
            restored = {r["date"] for r in series.attrs.get("repairs",[])}
            missing = {i for i,date in enumerate(dates_json(series.index)) if date in restored}
            origins = [end for end in range(max(floor,last-15),last+1)
                       if not any(end-1<=i<end+horizon for i in missing)]
            if len(origins)<8:
                raise ValueError("меньше восьми завершённых исторических траекторий")
            histories = [history_grid("arima",values,0,origins,horizon,period,member["window"],True,
                                      fitter=form.fit)[0] for member in members]
            weights = [member["weight"] for member in members]
            points = np.dot(weights,np.asarray([point for _,point in estimates]))+bias
            actual = np.stack([values[end:end+horizon] for end in origins])
            fitted_points = np.tensordot(weights,np.asarray(histories),axes=1)
            if form.transform == "log":
                # Relative paired errors preserve positivity after back-transformation.
                ratios = actual/fitted_points
                limits = (points*np.quantile(ratios,quantiles,axis=0)).T
            else:
                limits = (points+np.quantile(actual-fitted_points-bias,quantiles,axis=0)).T
            interval_method,interval_count = "paired",len(origins)
        else:
            fitted,points = estimates[0]
            points = points+bias
            limits = fitted.interval(horizon,confidence)+bias
    except ERRORS as exc:
        if len(members)==1:
            raise
        # If joint uncertainty cannot be estimated, use the calibrated primary window.
        original_error = str(exc)
        primary_order = sorted(members,key=lambda member:member["weight"],reverse=True)
        for member in primary_order:
            try:
                fitted,points = estimate(member)
                limits = fitted.interval(horizon,confidence)
                break
            except ERRORS:
                continue
        else:
            raise ValueError("Итоговая оценка ARIMA/SARIMA не сошлась ни на одном выбранном окне.") from exc
        members,estimates,bias = [dict(member,weight=1.)],[(fitted,points)],0.
        warning = f"Использовано одно окно: совместный интервал недоступен ({original_error})."
    if not np.isfinite(limits).all() or not np.isfinite(points).all():
        raise ValueError("ARIMA/SARIMA вернула нечисловой прогноз.")
    dominant = int(np.argmax([member["weight"] for member in members]))
    fitted = estimates[dominant][0]
    details = audit(fitted,dates_json(series.index[-len(fitted.values):]),None)
    mark_repairs(details,series)
    errors = np.array([r["error"] for r in details["states"] if r["error"] is not None and not r.get("repair")])
    diagnostics = residual_diagnostics(errors)
    dates = dates_json(pd.date_range(series.index[-1],periods=horizon+1,freq=offset)[1:])
    components = [dict(step=i,base=float(point),trend=0.,seasonal=0.) for i,point in enumerate(points,1)]
    issues = forecast_warnings(series,"arima",score,comparison,components,points,dates,diagnostics,bounds)
    if warning:
        issues.append(warning)
    if interval_count:
        issues.append(f"Интервал по {interval_count} совместным историческим траекториям. Целевые периоды могут перекрываться.")
    enriched = dict(calibration, members=[dict(member,points=fit_points.tolist(),
                                              coefficients=fit.specification["coefficients"])
                                          for member,(fit,fit_points) in zip(members,estimates)],
                    bias=bias,intervalMethod=interval_method,intervalCount=interval_count)
    return dict(model="arima",reason="Конфигурация и окно оценены на внутренней хронологической проверке.",
                mae=score["mae"],confidence=confidence,seed=seed,horizon=horizon,warnings=issues,
                forecast=[dict(date=date,point=float(point),lower=float(lo),upper=float(hi))
                          for date,point,(lo,hi) in zip(dates,points,limits)],
                details=dict(details,arima=dict(details["arima"],adf=calibration["adf"]),
                             econometric=enriched,components=components,diagnostics=diagnostics,
                             centered=[],paths=0,residual_mean=float(np.mean(errors)),quantiles=quantiles)),None


def derived_inflation(series, rows, indicator, period):
    if indicator != "Базовый индекс цен" or period != 12:
        return []
    levels = np.r_[series.to_numpy(),[row["point"] for row in rows]]
    n = len(series)
    if n < 12 or np.any(levels <= 0):
        return []
    return [dict(date=row["date"],point=float(100*(levels[i]/levels[i-12]-1)),
                 numerator=float(levels[i]),denominator=float(levels[i-12]),projected=i-12>=n)
            for i,row in enumerate(rows,n)]


def forecast(series, offset, period, comparison, horizon, confidence, choice="auto", seed=42, bounds=None,
             residual_window="all", residual_from="", residual_to=""):
    if choice == "ensemble":
        return forecast_ensemble(series,offset,period,comparison,horizon,confidence,seed,bounds)
    key = comparison["winner"] if choice == "auto" else choice
    score = next((item for item in comparison["scores"] if item["id"] == key),None)
    if score is None:
        raise ValueError("Эта модель недоступна в текущем сравнении.")
    if "excluded" in score:
        raise ValueError(score["excluded"])
    if score.get("econometric"):
        return forecast_economic(series,offset,period,comparison,score,horizon,confidence,seed,bounds)
    if score.get("window"):
        series = series.iloc[-score["window"]:]
    fitted = fit(key, series.to_numpy(), period)
    points = fitted.point(horizon)
    details = audit(fitted, dates_json(series.index), period if key in SEASONAL else None)
    mark_repairs(details,series)
    if isinstance(fitted, ArimaFit):
        prediction = fitted.model.get_forecast(horizon)
        limits = np.asarray(prediction.conf_int(alpha=1-confidence)) * fitted.scale + fitted.center
        if not np.isfinite(limits).all() or not np.isfinite(points).all():
            raise ValueError("ARIMA вернула нечисловой прогноз.")
        dates = dates_json(pd.date_range(series.index[-1], periods=horizon+1, freq=offset)[1:])
        se = (np.asarray(prediction.se_mean)*fitted.scale).tolist()
        errors = np.array([row["error"] for row in details["states"] if row["error"] is not None])
        diagnostics = residual_diagnostics(errors)
        components = [dict(step=i,base=float(point),trend=0.,seasonal=0.) for i,point in enumerate(points,1)]
        return dict(model=key, reason="ARIMA обучена на выбранной истории.", mae=score["mae"], confidence=confidence,
                    seed=seed, horizon=horizon, warnings=forecast_warnings(series,key,score,comparison,components,points,dates,diagnostics,bounds),
                    forecast=[dict(date=date,point=float(point),lower=float(lo),upper=float(hi))
                              for date,point,(lo,hi) in zip(dates,points,limits)],
                    details=dict(details, components=components, standard_errors=se, centered=[],paths=0,
                                 diagnostics=diagnostics,
                                 residual_mean=float(np.mean(errors)), quantiles=[(1-confidence)/2,(1+confidence)/2])), None
    rows = [(i,row) for i,row in enumerate(details["states"]) if row["error"] is not None and not row.get("repair")]
    if len(rows)<2:
        raise ValueError("Для оценки интервала нужны минимум два остатка по исходным фактам.")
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
    diagnostics = residual_diagnostics(all_errors)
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

