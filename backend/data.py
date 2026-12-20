import re
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Tick
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

MAX_ROWS = 10000
MAX_FILE = 8 * 1024 * 1024
FREQUENCIES = {
    "YS": "Годовая (начало)", "YE": "Годовая (конец)",
    "QS": "Квартальная (начало)", "QE": "Квартальная (конец)",
    "MS": "Месячная (начало)", "ME": "Месячная (конец)",
    "W": "Недельная", "D": "Ежедневная", "B": "По рабочим дням",
    "h": "Почасовая", "min": "Поминутная",
}
SEASONS = {"MS": 12, "ME": 12, "QS": 4, "QE": 4, "D": 7, "B": 5, "h": 24}
DEMOS = {
    "annual": ("Годовой ряд с линейным трендом", "annual.tsv"),
    "monthly": ("Месячный ряд с трендом и сезонностью", "monthly.tsv"),
    "stable": ("Стабильный ряд со случайными колебаниями", "stable.tsv"),
    "flat": ("Постоянный ряд", "flat.tsv"),
    "hicp": ("Гармонизированный индекс цен Германии · Евростат", "hicp-de.tsv"),
    "inflation": ("Инфляция России · Банк России", "inflation.tsv"),
    "gdp": ("Реальный ВВП России · МВФ", "gdp.tsv"),
    "turn": ("Смена направления тренда", "turn.tsv"),
}
DEMO_UNITS = {"inflation": "% год к году", "gdp": "трлн рублей в постоянных ценах", "hicp": "2015 = 100"}
DEMO_INDICATORS = {"hicp": "Базовый индекс цен", "inflation": "Темп роста или прироста", "gdp": "Денежный показатель"}


def demo_catalog():
    return [{"id": key, "name": DEMOS[key][0]} for key in ("hicp","inflation","gdp","monthly","turn","flat")]
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def workbook(data, filename, header=1, excel_engine=None):
    suffix = Path(filename).suffix.lower()
    if suffix in (".xlsx", ".xls"):
        if suffix == ".xlsx":
            with ZipFile(BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > 2000 or sum(item.file_size for item in entries) > 64 * 1024 * 1024:
                    raise ValueError("Содержимое книги Excel превышает допустимый объём.")
        return pd.ExcelFile(BytesIO(data), engine=excel_engine or ("openpyxl" if suffix == ".xlsx" else "xlrd"))
    if suffix not in (".csv", ".tsv"):
        raise ValueError("Поддерживаются файлы XLSX, XLS, TSV и CSV.")
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            content = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Сохраните текстовый файл в UTF-8.")
    return pd.read_csv(StringIO(content), sep="\t" if suffix == ".tsv" else None,
                       engine="python", skip_blank_lines=False, keep_default_na=False, skiprows=header-1, nrows=MAX_ROWS + 1)


def sheet_frame(book, sheet=None, header=1):
    if isinstance(book, pd.DataFrame):
        frame = book
    else:
        if sheet is not None and sheet not in book.sheet_names:
            raise ValueError("Лист не найден.")
        frame = pd.read_excel(book, sheet_name=sheet or book.sheet_names[0], header=header-1,
                              keep_default_na=False, nrows=MAX_ROWS + 1)
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Допустимо не более {MAX_ROWS} наблюдений.")
    if not 2 <= len(frame.columns) <= 200:
        raise ValueError("В таблице должно быть от 2 до 200 столбцов с заголовками.")
    frame.columns = frame.columns.map(str)
    return frame


def dates_json(index):
    return [stamp.isoformat(sep=" ") if stamp != stamp.normalize()
            else stamp.date().isoformat() for stamp in index]


def indicator_metadata(p):
    units, kind = p.get("units") or "", p.get("indicator") or ""
    lower, upper = p.get("lowerBound"), p.get("upperBound")
    for bound in (lower, upper):
        if bound is not None and (type(bound) not in (int, float) or not np.isfinite(bound)):
            raise ValueError("Допустимые границы должны быть конечными числами.")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("Нижняя допустимая граница должна быть не выше верхней.")
    return dict(units=units, indicator=kind, lowerBound=lower, upperBound=upper)


def parse_date(value):
    if pd.isna(value):
        return pd.NaT
    raw = str(value).strip().upper()
    if re.fullmatch(r"\d{4}(?:\.0+)?", raw):
        raw = raw[:4] + "-01-01"
    quarter = re.fullmatch(r"(\d{4})[- /]?(?:Q|КВ\.?\s*)([1-4])", raw)
    reverse = re.fullmatch(r"(?:Q|КВ\.?\s*)?([1-4])(?:\s*(?:КВ\.?|Q))?[- /]+(\d{4})", raw)
    if quarter or reverse and ("Q" in raw or "КВ" in raw):
        year, part = quarter.groups() if quarter else reverse.groups()[::-1]
        return pd.Timestamp(int(year), 3 * int(part) - 2, 1)
    month = re.fullmatch(r"(0?[1-9]|1[0-2])[./-](\d{4})", raw)
    if month:
        raw = f"{month[2]}-{int(month[1]):02}-01"
    if re.fullmatch(r"\d{4}[./]\d{1,2}", raw):
        raw = re.sub(r"[./]", "-", raw) + "-01"
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", raw):
        return pd.NaT
    ambiguous = re.fullmatch(r"(\d{1,2})/(\d{1,2})/\d{4}(?:\s.*)?", raw)
    if ambiguous and all(1 <= int(part) <= 12 for part in ambiguous.groups()):
        return pd.NaT
    stamp = pd.to_datetime(raw, errors="coerce", dayfirst=not bool(re.match(r"^\d{4}[-/.]", raw)))
    if pd.isna(stamp) or stamp.tz is not None or not 1700 <= stamp.year <= 2200:
        return pd.NaT
    return stamp


def probable_frequency(index):
    candidates = []
    for code in FREQUENCIES:
        offset = calendar_offset(index,code)
        if not offset.is_on_offset(index[0]):
            continue
        # Count single calendar steps, so February and leap years have equal weight.
        matches = np.mean(index[:-1]+offset == index[1:])
        if matches >= .5 and (isinstance(offset,Tick) or all(offset.is_on_offset(t) for t in index)):
            candidates.append((matches,code))
    candidates.sort(reverse=True)
    if not candidates or candidates[0][0] < .65 or (len(candidates)>1 and candidates[0][0]-candidates[1][0]<.1):
        labels = ", ".join(FREQUENCIES[c] for _,c in candidates)
        raise ValueError("Частота неоднозначна. Подтвердите её вручную в поле «Частота». " + labels
                         if candidates else "Нерегулярные интервалы. Проверьте даты или выберите частоту вручную.")
    return candidates[0][1]


def calendar_offset(index, requested):
    if requested in ("YS","YE","QS","QE"):
        month = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()[index[0].month-1]
        requested = f"{requested}-{month}"
    if requested == "W":
        requested = "W-" + ("MON","TUE","WED","THU","FRI","SAT","SUN")[index[0].weekday()]
    return to_offset(requested)


def frequency(index, requested, allow_gaps=False):
    if requested and requested not in FREQUENCIES:
        raise ValueError("Выберите частоту из списка.")
    inferred = requested or pd.infer_freq(index)
    offset = calendar_offset(index,inferred or probable_frequency(index))
    start, end = index[[0, -1]]
    if not offset.is_on_offset(start):
        raise ValueError("Первая дата находится вне выбранной календарной сетки.")
    if isinstance(offset, Tick) and (end.value - start.value) // offset.nanos >= MAX_ROWS:
        nanos = offset.nanos
        positions = index.as_unit("ns").asi8 - start.value
        missing_count = int(positions[-1] // nanos + 1 - np.count_nonzero(positions % nanos == 0))
        off_count = int(np.count_nonzero(positions % nanos))
        if missing_count or off_count:
            raise ValueError(f"Пропущено периодов: {missing_count}. Дат вне сетки: {off_count}. Исправьте данные.")
    else:
        if offset.rule_code=="B" and np.busday_count(start.date(),end.date())>=MAX_ROWS:
            raise ValueError("Календарная сетка превышает 10 000 периодов.")
        grid = pd.date_range(start, end, freq=offset)
        if len(grid)>MAX_ROWS:
            raise ValueError("Календарная сетка превышает 10 000 периодов.")
        missing = grid.difference(index)
        off_grid = index.difference(grid)
        if len(off_grid) or (not inferred and len(index)<.6*len(grid)):
            raise ValueError(f"Нерегулярный ряд. Дат вне сетки: {len(off_grid)}. Проверьте частоту и даты.")
        if len(missing) and not allow_gaps:
            raise ValueError(f"Пропущено периодов: {len(missing)} ({', '.join(dates_json(missing[:5]))}). "
                             f"Дат вне сетки: {len(off_grid)}. Исправьте данные или выберите другую частоту.")
    return offset


def prepare(frame, date_col, value_col, requested=None, header=1, allow_gaps=False):
    if date_col == value_col or date_col not in frame or value_col not in frame:
        raise ValueError("Выберите два разных столбца с датами и значениями.")
    if len(frame) < 8:
        raise ValueError("Нужно не менее 8 наблюдений.")
    dates = frame[date_col].map(parse_date)
    numeric = frame[value_col].astype(str).str.strip().str.translate(
        str.maketrans({"−": "-", "е": "e", "Е": "E"}))
    grouped = numeric.str.fullmatch(r"[+-]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?")
    numeric.loc[grouped] = numeric.loc[grouped].str.replace(r"[ \u00a0\u202f]", "", regex=True)
    values = pd.to_numeric(numeric.str.replace(",", ".", regex=False), errors="coerce")
    issues = []
    for label, raw, bad in [
        ("некорректные или пустые даты (для неоднозначных дат используйте ГГГГ-ММ-ДД)", frame[date_col], dates.isna()),
        ("некорректные или пустые значения", frame[value_col], ~np.isfinite(values) | (values.abs() > 1e100)),
        ("повторяющиеся даты", frame[date_col], dates.notna() & dates.duplicated(keep=False)),
    ]:
        rows = np.flatnonzero(bad)
        if rows.size:
            examples = ", ".join(f"{i+header+1} ({str(raw.iloc[i])[:80]!r})" for i in rows[:8])
            issues.append(f"{label} — {len(rows)}, строки {examples}")
    if issues:
        raise ValueError("Исправьте таблицу: " + "; ".join(issues) + ".")
    series = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(dates)).sort_index()
    offset = frequency(series.index, requested, allow_gaps)
    period = SEASONS.get(offset.rule_code.split("-")[0]) if offset.n == 1 else None
    return series, offset, period


def resolve_gaps(series,offset,choice):
    grid = pd.date_range(series.index[0],series.index[-1],freq=offset)
    if len(grid)==len(series):
        return series, None
    aligned = series.reindex(grid)
    dates = dates_json(grid)
    known = np.flatnonzero(aligned.notna())
    gaps = []
    ranges = []
    method = choice.get("method","")
    manual = choice.get("manual",{})
    first = 0
    for a,b in zip(known,known[1:]):
        if b==a+1:
            continue
        if a-first+1>=8:
            ranges.append([dates[first],dates[a]])
        first = b
        left,right = float(aligned.iloc[a]),float(aligned.iloc[b])
        for i in range(a+1,b):
            value = None
            if method=="linear":
                value = left+(i-a)/(b-a)*(right-left)
            elif method=="forward":
                value = left
            elif method=="manual":
                try:
                    value = float(str(manual[dates[i]]).replace(",","."))
                except (KeyError,ValueError):
                    raise ValueError(f"Укажите значение за {dates[i]}.") from None
                if not np.isfinite(value) or abs(value)>1e100:
                    raise ValueError(f"Проверьте значение за {dates[i]}.")
            gaps.append(dict(date=dates[i],a=dates[a],b=dates[b],left=left,right=right,
                             step=int(i-a),span=int(b-a),method=method,value=value))
            if value is not None:
                aligned.iloc[i] = value
    if len(grid)-first>=8:
        ranges.append([dates[first],dates[-1]])
    report = dict(expected=len(grid),actual=len(series),gaps=gaps,ranges=ranges,
                  frequency=FREQUENCIES.get(offset.rule_code.split("-")[0],offset.freqstr))
    if method=="range":
        start,end = choice.get("start",""),choice.get("end","")
        if start not in dates or end not in dates or not any(a<=start<=end<=b for a,b in ranges):
            raise ValueError("Выберите непрерывный диапазон без пропусков.")
        aligned = aligned.iloc[dates.index(start):dates.index(end)+1]
        if len(aligned)<8:
            raise ValueError("В диапазоне нужно минимум 8 наблюдений.")
        report["range"] = [start,end,len(aligned)]
    if not choice.get("confirmed") or method not in ("range","linear","forward","manual"):
        return None,report
    aligned.attrs["repairs"] = [] if method=="range" else gaps
    return aligned,None


def prepared_excel(source):
    repairs = {r["date"]:r for r in source.get("repairs",[])}
    labels = {"linear":"Линейная интерполяция","forward":"Последнее значение","manual":"Вручную"}
    rows = []
    for date,value in zip(source["dates"],source["values"]):
        item = repairs.get(date,{})
        rows.append([pd.Timestamp(date),value, "Восстановлено" if item else "Факт",
                     labels.get(item.get("method")),item.get("a"),item.get("left"),item.get("b"),item.get("right")])
    out = BytesIO()
    pd.DataFrame(rows,columns=["Дата","Значение","Статус","Метод","Дата слева","Слева","Дата справа","Справа"]).to_excel(
        out,index=False,engine="openpyxl")
    return out.getvalue()


def describe(series, offset, period):
    y = series.to_numpy()
    n = len(y)
    x = np.arange(n)
    slope, intercept = np.polyfit(x, y, 1)
    dates = dates_json(series.index)
    variation = y[-1] - y[0]
    decomposition = None
    seasonal_strength = None
    seasonal_audit = {}
    if period and n >= 2 * period:
        parts = seasonal_decompose(y, model="additive", period=period)
        mask = np.isfinite(parts.resid)
        noise = parts.resid[mask]
        denominator = np.var(noise + parts.seasonal[mask])
        seasonal_audit = {"varResid": float(np.var(noise)), "varSeasonResid": float(denominator)}
        detrended = y - parts.trend
        phase_means = np.array([np.nanmean(detrended[j::period]) for j in range(period)])
        seasonal_audit.update({f"phase{j}": float(mean) for j,mean in enumerate(phase_means)})
        seasonal_audit["phaseMean"] = float(phase_means.mean())
        if denominator > 0 and np.ptp(y):
            seasonal_strength = float(max(0, 1 - np.var(noise) / denominator))
        decomposition = {key: [float(v) if np.isfinite(v) else None for v in getattr(parts, key)]
                         for key in ("trend", "seasonal", "resid")}
    name = offset.rule_code.split("-")[0]
    fitted = intercept + slope * x
    total = np.sum((y - y.mean()) ** 2)
    trend_sse = np.sum((y - fitted) ** 2)
    median = np.median(y - fitted)
    mad = np.median(np.abs(y - fitted - median))
    outliers = np.flatnonzero(np.abs(y - fitted - median) > 3.5 * mad / .67448975) if mad > 0 else []
    median_values = np.partition(y, ((n-1)//2, n//2))[[(n-1)//2, n//2]]
    centered = y - y.mean()
    with np.errstate(over="ignore"):
        relative = float((variation / y[0]) * 100) if y[0] else None
    return {
        "dates": dates, "values": y.tolist(),
        "stats": {"count": n, "start": dates[0], "end": dates[-1], "freq": offset.freqstr,
                  "frequency": FREQUENCIES.get(name, offset.freqstr), "period": period,
                  "mean": float(y.mean()), "median": float(np.median(y)),
                  "min": float(y.min()), "max": float(y.max()),
                  "std": float(y.std(ddof=1)), "variance": float(y.var(ddof=1)),
                  "change": float(variation), "relative": relative if relative is None or np.isfinite(relative) else None},
        "trend": fitted.tolist(), "slope": float(slope), "decomposition": decomposition,
        "explanation": {"sum": float(np.sum(y)), "total": float(total), "trendSse": float(trend_sse),
                        "meanTime": float(x.mean()), "timeSquares": float(np.sum((x-x.mean())**2)),
                        "cross": float(np.dot(x-x.mean(),y-y.mean())), "medianLeft": float(median_values[0]),
                        "medianRight": float(median_values[1]), "mad": float(mad), "medianResid": float(median),
                        "threshold": float(3.5 * mad / .67448975),
                        "acfCross": float(np.dot(centered[1:],centered[:-1])), **seasonal_audit},
        "diagnostics": {"intercept": float(intercept), "r2": float(1 - trend_sse/total) if total else None,
                        "seasonal_strength": seasonal_strength, "outliers": [dates[i] for i in outliers]},
        "acf": acf(y, nlags=min(40, n - 1), fft=True).tolist() if np.ptp(y) else None,
    }

