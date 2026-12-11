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
}
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
pd.set_option("future.infer_freq_returns_offset", True)


def workbook(data, filename):
    suffix = Path(filename).suffix.lower()
    if suffix in (".xlsx", ".xls"):
        if suffix == ".xlsx":
            with ZipFile(BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > 2000 or sum(item.file_size for item in entries) > 64 * 1024 * 1024:
                    raise ValueError("Содержимое книги Excel превышает допустимый объём.")
        return pd.ExcelFile(BytesIO(data), engine="openpyxl" if suffix == ".xlsx" else "xlrd")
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
                       engine="python", skip_blank_lines=False, nrows=MAX_ROWS + 1)


def sheet_frame(book, sheet=None):
    if isinstance(book, pd.DataFrame):
        frame = book
    else:
        if sheet is not None and sheet not in book.sheet_names:
            raise ValueError("Лист не найден.")
        frame = pd.read_excel(book, sheet_name=sheet or book.sheet_names[0], nrows=MAX_ROWS + 1)
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Допустимо не более {MAX_ROWS} наблюдений.")
    if not 2 <= len(frame.columns) <= 200:
        raise ValueError("В таблице должно быть от 2 до 200 столбцов с заголовками.")
    frame.columns = frame.columns.map(str)
    return frame


def dates_json(index):
    return [stamp.isoformat(sep=" ") if stamp != stamp.normalize()
            else stamp.date().isoformat() for stamp in index]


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
    stamp = pd.to_datetime(raw, errors="coerce", dayfirst=not bool(re.match(r"^\d{4}[-/.]", raw)))
    if pd.isna(stamp) or stamp.tz is not None or not 1700 <= stamp.year <= 2200:
        return pd.NaT
    return stamp


def frequency(index, requested):
    if requested and requested not in FREQUENCIES:
        raise ValueError("Выберите частоту из списка.")
    if requested == "W":
        requested = "W-" + ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")[index[0].weekday()]
    inferred = pd.infer_freq(index)
    code = requested or inferred
    if code is None:
        raise ValueError("Частота не определена. Укажите её вручную для проверки календарной сетки.")
    offset = to_offset(code)
    if requested in ("YS", "YE", "QS", "QE"):
        month = index[0].strftime("%b").upper()
        offset = to_offset(f"{requested}-{month}")
    start, end = index[[0, -1]]
    if not offset.is_on_offset(start):
        raise ValueError("Первая дата находится вне выбранной календарной сетки.")
    if isinstance(offset, Tick) and (end.value - start.value) // offset.nanos > 20000:
        nanos = offset.nanos
        positions = index.as_unit("ns").asi8 - start.value
        missing_count = int(positions[-1] // nanos + 1 - np.count_nonzero(positions % nanos == 0))
        off_count = int(np.count_nonzero(positions % nanos))
        if missing_count or off_count:
            raise ValueError(f"Пропущено периодов: {missing_count}. Дат вне сетки: {off_count}. Исправьте данные.")
    else:
        grid = pd.date_range(start, end, freq=offset)
        missing = grid.difference(index)
        off_grid = index.difference(grid)
        if len(missing) or len(off_grid):
            raise ValueError(f"Пропущено периодов: {len(missing)} ({', '.join(dates_json(missing[:5]))}). "
                             f"Дат вне сетки: {len(off_grid)}. Исправьте данные или выберите другую частоту.")
    return offset


def prepare(frame, date_col, value_col, requested=None):
    if date_col == value_col or date_col not in frame or value_col not in frame:
        raise ValueError("Выберите два разных столбца с датами и значениями.")
    if len(frame) < 8:
        raise ValueError("Нужно не менее 8 наблюдений.")
    dates = frame[date_col].map(parse_date)
    values = pd.to_numeric(frame[value_col].astype(str).str.strip().str.replace(",", ".", regex=False),
                           errors="coerce")
    issues = []
    for label, bad in [
        ("некорректные или пустые даты", dates.isna()),
        ("некорректные или пустые значения", ~np.isfinite(values) | (values.abs() > 1e100)),
        ("повторяющиеся даты", dates.notna() & dates.duplicated(keep=False)),
    ]:
        rows = np.flatnonzero(bad) + 2
        if rows.size:
            issues.append(f"{label} — {len(rows)}, строки {', '.join(map(str, rows[:8]))}")
    if issues:
        raise ValueError("Исправьте таблицу: " + "; ".join(issues) + ".")
    series = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(dates)).sort_index()
    offset = frequency(series.index, requested)
    period = SEASONS.get(offset.rule_code.split("-")[0]) if offset.n == 1 else None
    return series, offset, period


def describe(series, offset, period):
    y = series.to_numpy()
    n = len(y)
    x = np.arange(n)
    slope, intercept = np.polyfit(x, y, 1)
    dates = dates_json(series.index)
    variation = y[-1] - y[0]
    decomposition = None
    if period and n >= 2 * period:
        parts = seasonal_decompose(y, model="additive", period=period)
        decomposition = {key: [float(v) if np.isfinite(v) else None for v in getattr(parts, key)]
                         for key in ("trend", "seasonal", "resid")}
    name = offset.rule_code.split("-")[0]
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
        "trend": (intercept + slope * x).tolist(), "slope": float(slope), "decomposition": decomposition,
        "acf": acf(y, nlags=min(40, n - 1), fft=True).tolist() if np.ptp(y) else None,
    }

