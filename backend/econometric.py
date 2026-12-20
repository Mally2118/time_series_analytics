"""Bounded model selection and Kalman forecasting in the economic series' scale."""
from dataclasses import dataclass
import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf
from statsmodels.tools.sm_exceptions import ConvergenceWarning, SingularMatrixWarning

from .engine import ArimaFit, ensemble_weights

LOG_FORBIDDEN = {"Темп роста или прироста", "Темп роста", "Темп прироста", "Процент", "Процентная ставка"}
ERRORS = (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Specification:
    transform: str
    order: tuple
    seasonal: tuple = (0, 0, 0, 0)

    def values(self, y):
        if self.transform != "log":
            return y
        if np.any(y <= 0):
            raise ValueError("Логарифмы требуют положительных наблюдений.")
        return np.log(y)

    def fit(self, y):
        x = self.values(y)
        scale, center = float(x.std()), float(x[0])
        if len(y) < 12 or not scale or not np.ptp(x):
            raise ValueError("Нужны минимум 12 наблюдений и непостоянный ряд.")
        if self.seasonal[-1] and len(y) < 3*self.seasonal[-1]:
            raise ValueError("Для SARIMA нужны три полных сезонных цикла.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.filterwarnings("ignore", message=".*starting .* parameters.*")
            normalized = (x-center)/scale
            estimator = SARIMAX(normalized, order=self.order, seasonal_order=self.seasonal,
                                trend="c", simple_differencing=False)
            # Conditional Gaussian MLE for a random walk with drift. A numerical
            # optimizer often fails at the zero-variance boundary of geometric data.
            analytic = self.transform == "log" and self.order == (0,1,0) and not any(self.seasonal)
            if analytic:
                increments = np.diff(normalized)
                variance = max(float(increments.var()), np.finfo(float).eps**2)
                model = estimator.filter([increments.mean(), variance])
            else:
                model = estimator.fit(disp=False, maxiter=40)
        k = len(model.params)
        n = model.nobs_effective
        if ((not analytic and not model.mle_retvals.get("converged")) or n <= k+1 or not np.isfinite(model.aic)
                or not np.isfinite(model.forecast(2)).all()
                or any(np.abs(roots).min(initial=np.inf) <= 1 for roots in (model.arroots, model.maroots))):
            raise ValueError("Оптимизация не сошлась или решение неустойчиво.")
        # Tiny innovations can be treated as singular by the filter.
        # Evaluate the likelihood directly on the n first differences.
        llf = float(model.llf)
        if analytic:
            llf = -.5*n*(np.log(2*np.pi*variance)+increments.var()/variance)
        aic = 2*k-2*llf
        spec = dict(transform=self.transform, order=list(self.order), seasonal=list(self.seasonal),
                    ar=model.arparams.tolist(), ma=model.maparams.tolist(),
                    seasonalAr=model.seasonalarparams.tolist(), seasonalMa=model.seasonalmaparams.tolist(),
                    aic=float(aic), aicc=float(aic+2*k*(k+1)/(n-k-1)), llf=float(llf), k=k,
                    scale=scale, center=center, intercept=float(model.params[0]),
                    coefficients=model.params.tolist(), adf=[])
        return EconomicFit(y,model,None,scale,center,spec,self)


@dataclass
class EconomicFit(ArimaFit):
    form: Specification | None = None

    def from_state(self, x):
        x = np.asarray(x)*self.scale+self.center
        if self.form.transform == "log":
            with np.errstate(over="raise", invalid="raise"):
                return np.exp(x)
        return x

    def to_state(self, x):
        return (self.form.values(x)-self.center)/self.scale

    def point(self, horizon):
        return self.from_state(self.model.forecast(horizon))

    def fitted(self):
        points = np.asarray(self.model.fittedvalues).copy()
        burn = max(1,self.model.loglikelihood_burn)
        points[:burn] = 0.
        points = self.from_state(points)
        points[:burn] = np.nan
        return points

    def interval(self, horizon, confidence):
        prediction = self.model.get_forecast(horizon)
        return self.from_state(prediction.conf_int(alpha=1-confidence))

    def training_details(self, y):
        return dict(self.specification, **dependence(y,self.form.seasonal[-1]))


def dependence(y, period):
    scaled = (y-y[0])/max(np.std(y),np.finfo(float).tiny)
    if len(y) < 12 or np.ptp(scaled) == 0:
        return dict(adf=[], trendACF=[], trendPACF=[], seasonStrength=None)
    # Remove a linear trend before checking whether a repeated seasonal pattern remains.
    t = np.linspace(-1.,1.,len(y))
    detrended = scaled-np.mean(scaled)-t*np.dot(t,scaled)/np.dot(t,t)
    strength = None
    if period and len(y) >= 3*period and np.std(detrended) > 1e-8:
        strength = float(acf(detrended,nlags=period,fft=True)[period])
    diff = np.diff(scaled)
    lag = min(3,len(diff)//2-1)
    correlations = acf(diff,nlags=lag,fft=True) if np.std(diff) > 1e-9 else np.zeros(lag+1)
    partial = pacf(diff,nlags=lag,method="ywm") if np.std(diff) > 1e-9 else np.zeros(lag+1)
    tests = []
    for d, z in enumerate((scaled,diff)):
        if np.std(z) > 1e-9:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",FutureWarning)
                warnings.simplefilter("error",SingularMatrixWarning)
                try:
                    statistic,p,*_ = adfuller(z,maxlag=min(3,len(z)//4),autolag=None)
                except (SingularMatrixWarning,*ERRORS):
                    continue
            if np.isfinite([statistic,p]).all():
                tests.append(dict(d=d,p=[float(p)],statistic=[float(statistic)]))
    return dict(adf=tests,trendACF=correlations.tolist(),trendPACF=partial.tolist(),seasonStrength=strength)


def choose_form(y, period, indicator, depth, transform=None):
    """Screen orders on an early prefix; select transforms by later, level-scale errors."""
    depth = min(depth,6,max(1,(len(y)-13)//3))
    split = max(12,len(y)-depth-2)
    train = y[:split]
    diagnostics = dependence(train,period)
    seasonal = (period and period <= 24 and diagnostics["seasonStrength"] is not None
                and diagnostics["seasonStrength"] > max(.25,1.96/np.sqrt(len(train))))
    forms = [("level",0,0),("difference",1,0)]
    if indicator not in LOG_FORBIDDEN and np.all(train > 0):
        forms.append(("log",1,0))
    if seasonal:
        forms.append(("seasonal",0,1))
    # ACF/PACF screen a third simple order; ADF is recorded and never vetoes a transform.
    ac, pc = diagnostics["trendACF"], diagnostics["trendPACF"]
    extra = (0,1) if ac and abs(ac[1]) > max(abs(pc[1]),abs(pc[2])) else (2,0) if pc and abs(pc[2]) > abs(ac[1]) else (0,1)
    groups, candidates = {}, []
    for kind,d,D in forms:
        if transform and kind != transform:
            continue
        orders = [(0,0,0,0),(1,0,0,0),(*extra,0,0)]
        if seasonal and kind in ("level","difference","seasonal"):
            orders.append((1,0,1,0) if not D else (0,1,0,1))
        for p,q,P,Q in orders:
            form = Specification(kind,(p,d,q),(P,D,Q,period) if P or D or Q else (0,0,0,0))
            entry = dict(transform=kind,order=list(form.order),seasonal=list(form.seasonal))
            try:
                fit = form.fit(train)
                entry.update(aicc=fit.specification["aicc"])
                # Only compare likelihoods on the same transform and integration orders.
                group = (kind,D)
                if group not in groups or entry["aicc"] < groups[group].specification["aicc"]:
                    groups[group] = fit
            except ERRORS as exc:
                entry["excluded"] = str(exc)
            candidates.append(entry)
    scores = []
    for fitted in groups.values():
        state = fitted.model
        points = []
        try:
            for end in range(split,len(y)-depth+1):
                points.append(fitted.from_state(state.forecast(depth))-y[end:end+depth])
                state = state.extend(fitted.to_state(y[end:end+1]))
            if not points:  # exactly 12 observations: retain a viable level configuration
                if fitted.form.transform == "level":
                    scores.append((0.,fitted))
                continue
            error = float(np.mean(np.abs(points)))
            if np.isfinite(error):
                scores.append((error,fitted))
        except ERRORS:
            continue
    if not scores:
        raise ValueError("Нет устойчивой конфигурации ARIMA/SARIMA для доступной истории.")
    best = min(scores,key=lambda item:item[0])[1]
    selection = dict(diagnostics, candidates=candidates, transformHorizon=depth,
                     transformScores=[dict(transform=f.form.transform,mae=err) for err,f in scores])
    return best.form, selection


def windows_for(period):
    return (24,36,60,120) if period == 12 else (12,20,32,48) if period == 4 else (12,20,30,50)


def calibrate(values,start,stop,steps,period,indicator,window,history_grid,combination=True,correction=True,transform=None):
    """All transform, window, blend and bias choices use only observations before stop."""
    depth = min(steps,6,max(1,(stop-start-20)//2))
    form_end = stop-2*depth-6
    if form_end-start < 14:
        form_end = stop
    form,details = choose_form(values[start:form_end],period,indicator,depth,transform)
    fit = form.fit
    default = dict(window=window if type(window) is int else None,weight=1.)
    if form_end == stop:
        return form,details,[default],0.,[],{}

    # Separate complete forecast blocks for selecting weights/bias and checking them.
    midpoint = stop-depth-3
    tuning = list(range(midpoint-depth-3,midpoint-depth+1))
    checking = list(range(midpoint,stop-depth+1))
    options = (None,*windows_for(period)) if window == "auto" else (default["window"],)
    grids, sizes = [], []
    for size in options:
        if size and (size > tuning[0]-start or size < (3*form.seasonal[-1] or 12)):
            continue
        try:
            grid,_ = history_grid("arima",values,start,tuning+checking,depth,period,size,True,fitter=fit)
            if np.isfinite(grid).all():
                grids.append(grid)
                sizes.append(size)
        except ERRORS:
            continue
    if not grids:
        return form,details,[default],0.,[],{}
    matrix = np.asarray(grids)
    train = np.stack([values[i:i+depth] for i in tuning])
    test = np.stack([values[i:i+depth] for i in checking])
    train_matrix = matrix[:,:len(tuning)].reshape(len(sizes),-1).T
    test_matrix = matrix[:,len(tuning):].reshape(len(sizes),-1).T
    errors = np.mean(np.abs(train_matrix-train.ravel()[:,None]),axis=0)
    baseline_errors = np.mean(np.abs(test_matrix-test.ravel()[:,None]),axis=0)
    pooled_errors = (errors+baseline_errors)/2
    best = int(np.argmin(pooled_errors))
    weights = np.eye(len(sizes))[best]
    base = float(baseline_errors[best])
    best_check = float(np.min(baseline_errors))
    options = []
    if combination and len(sizes)>1:
        equal = np.full(len(sizes),1/len(sizes))
        epsilon = max(float(np.max(errors))*1e-8,np.finfo(float).tiny)
        inverse = 1/(errors+epsilon)
        options = [("equal",equal),("inverse",inverse/inverse.sum()),
                   ("mae",ensemble_weights(train_matrix,train.ravel()))]
    tried = [dict(method=method,mae=float(np.mean(np.abs(test_matrix @ w-test.ravel())))) for method,w in options]
    method = "single"
    if tried:
        winner = min(range(len(tried)),key=lambda i:tried[i]["mae"])
        if tried[winner]["mae"] < best_check*(1-1e-9) and np.count_nonzero(options[winner][1]>1e-9)>1:
            method,weights = options[winner]
    bias = float(np.mean(train.ravel()-train_matrix @ weights))
    checks = test.ravel()-test_matrix @ weights
    # A constant correction must improve a disjoint block and preserve positivity for log models.
    corrected = float(np.mean(np.abs(checks-bias)))
    uncorrected = float(np.mean(np.abs(checks)))
    applied = bool(correction and form.transform != "log" and bias*checks.mean()>0 and corrected < uncorrected*(1-1e-9))
    summary = dict(method=method, horizon=depth, tuning=len(tuning), checking=len(checking),
                   singleMAE=base, bestSingleValidationMAE=best_check, blendScores=tried, validationMAE=uncorrected,
                   bias=bias,biasMAE=corrected,biasApplied=applied)
    members = [dict(window=size,weight=float(weight)) for size,weight in zip(sizes,weights) if weight>0]
    candidates = [dict(window=size,mae=float(error),horizon=depth) for size,error in zip(sizes,pooled_errors)]
    return form,details,members,bias if applied else 0.,candidates,summary
