import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt, ExponentialSmoothing

NAMES = ['Наивная', 'Холта', 'Хольта–Уинтерса']

def prepare(frame, date_col, value_col):
    if date_col == value_col: raise ValueError('Выберите разные столбцы.')
    raw = frame[date_col]
    if raw.astype(str).str.fullmatch(r'\d{4}(?:\.0)?').all():
        dates = pd.to_datetime(raw.astype(float).astype(int).astype(str), format='%Y', errors='coerce')
    else:
        dates = pd.to_datetime(raw, errors='coerce', dayfirst=False) if pd.api.types.is_datetime64_any_dtype(raw) or raw.astype(str).str.match(r'^\d{4}-\d{2}-\d{2}').all() else pd.to_datetime(raw, errors='coerce', dayfirst=True)
    values = pd.to_numeric(frame[value_col].astype(str).str.replace(',', '.', regex=False), errors='coerce')
    if dates.isna().any() or not np.isfinite(values).all(): raise ValueError('Есть некорректные даты или значения. Исправьте файл.')
    s = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(dates)).sort_index()
    if len(s)<8 or s.index.has_duplicates: raise ValueError('Нужно не менее 8 наблюдений без повторяющихся дат.')
    freq = pd.infer_freq(s.index)
    if freq is None: raise ValueError('Частота не определена: проверьте пропущенные периоды и регулярность дат.')
    offset = pd.tseries.frequencies.to_offset(freq)
    name = offset.name.upper()
    m = 12 if name in ('MS','M','ME') else 4 if name == 'Q' or name.startswith(('QS','Q-','QE')) else 7 if name=='D' else 5 if name=='B' else None
    if offset.n != 1: m = None
    return s, freq, m

def fit(name, y, m):
    if name == NAMES[0]: return None
    if name == NAMES[1]: return Holt(y, initialization_method='estimated').fit(optimized=True)
    return ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=m, initialization_method='estimated').fit(optimized=True)

def point(name, model, y, h):
    return np.repeat(y[-1], h) if model is None else np.asarray(model.forecast(h))

def analyze(s, freq, m, h, confidence=0.95, paths=5000):
    y = s.to_numpy(); k=max(1,len(y)//5); train=y[:-k]; test=y[-k:]
    candidates=NAMES[:2]+([NAMES[2]] if m and len(train)>=2*m else [])
    scores=[]; failures=[]
    for name in candidates:
        try:
            model=fit(name,train,m)
            if model is not None and not model.mle_retvals.success: raise ValueError('оптимизация не сошлась')
            pred=point(name,model,train,k)
            if not np.isfinite(pred).all(): raise ValueError('некорректный прогноз')
            scores.append((name,float(np.mean(np.abs(test-pred)))))
        except Exception as e: failures.append(f'{name}: {e}')
    scores.sort(key=lambda x:x[1]); winner=scores[0][0]; model=fit(winner,y,m)
    if model is not None and not model.mle_retvals.success: raise ValueError('Оптимизация на полном ряде не сошлась.')
    pred=point(winner,model,y,h)
    residual=np.diff(y) if model is None else y-np.asarray(model.fittedvalues)
    residual=residual-residual.mean(); rng=np.random.default_rng(42)
    errors=rng.choice(residual,size=(h,paths),replace=True)
    sims=y[-1]+np.cumsum(errors,axis=0) if model is None else np.asarray(model.simulate(h,anchor='end',repetitions=paths,error='add',random_errors=errors))
    q=(1-confidence)/2; lo,hi=np.quantile(sims,[q,1-q],axis=1)
    idx=pd.date_range(start=s.index[-1],periods=h+1,freq=freq)[1:]
    result=pd.DataFrame({'Прогноз':pred,'Нижняя граница':lo,'Верхняя граница':hi},index=idx)
    params={} if model is None else {key:float(model.params[key]) for key in ['smoothing_level','smoothing_trend','smoothing_seasonal'] if np.isfinite(model.params[key])}
    return result,scores,winner,params,k,failures
