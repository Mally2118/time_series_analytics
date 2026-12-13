"""Pure operation adapter for the browser worker."""
import csv
import json
from io import BytesIO, StringIO
from pathlib import Path
from uuid import uuid4

import pandas as pd
from pandas.tseries.frequencies import to_offset

from . import data, engine


def dispatch(path, p, source, uploaded, progress=None):
    if path == "/config":
        return {"frequencies": data.FREQUENCIES, "models": engine.NAMES, "maxHorizon": engine.MAX_HORIZON,
                "demos": [{"id": key, "name": label} for key, (label, _) in data.DEMOS.items()]}
    if path in ("/upload", "/preview", "/validate"):
        filename = p["filename"]
        excel = Path(filename).suffix.lower() in (".xlsx", ".xls")
        book = data.workbook(uploaded, filename, p["header"], excel_engine="calamine")
        try:
            sheets = book.sheet_names if excel else []
            sheet = p.get("sheet") or (sheets[0] if sheets else None)
            try:
                frame = data.sheet_frame(book, sheet, p["header"])
            except ValueError as exc:
                if path == "/validate":
                    raise
                return dict(filename=filename, sheets=sheets, sheet=sheet, columns=[], rows=[], count=0, issue=str(exc))
            if path != "/validate":
                return dict(filename=filename, sheets=sheets, sheet=sheet, columns=frame.columns.tolist(),
                            rows=json.loads(frame.head(10).to_json(orient="values", date_format="iso")), count=len(frame))
            series, offset, period = data.prepare(frame, p["date"], p["value"], p.get("frequency"), p["header"])
            return dict(data.describe(series, offset, period), name=filename, valueName=p["value"],
                        **data.indicator_metadata(p))
        finally:
            if excel:
                book.close()
    if path.startswith("/demo/"):
        name, filename = data.DEMOS[path.split("/")[-1]]
        frame = pd.read_csv(data.EXAMPLES / filename, sep="\t")
        series, offset, period = data.prepare(frame, "Date", "Value")
        return dict(data.describe(series, offset, period), name=name + " · синтетические данные", valueName="Value")
    if path == "/export":
        from base64 import b64encode
        rows = p["forecast"]
        labels = ["Дата", "Точечный прогноз", "Нижняя граница", "Верхняя граница"]
        fields = ["date", "point", "lower", "upper"]
        if p["kind"] == "csv":
            out = StringIO()
            writer = csv.writer(out)
            writer.writerow(labels)
            writer.writerows([row[f] for f in fields] for row in rows)
            raw = out.getvalue().encode("utf-8-sig")
        else:
            out = BytesIO()
            frame = pd.DataFrame(rows, columns=fields)
            frame["date"] = pd.to_datetime(frame["date"], format="mixed")
            frame.to_excel(out, index=False, header=labels, engine="openpyxl")
            raw = out.getvalue()
        return b64encode(raw).decode("ascii")
    if not source:
        raise ValueError("Подтвердите загрузку ряда.")
    stats = source["stats"]
    series = pd.Series(source["values"], index=pd.to_datetime(source["dates"], format="mixed"))
    offset, period = to_offset(stats["freq"]), stats["period"]
    if path == "/forecast-end":
        return {"date": engine.forecast_end(series, offset, int(p["horizon"]))}
    mode, validation_horizon = p.get("validationMode", "holdout"), p.get("validationHorizon", 1)
    comp = p.get("comparison")
    if not comp or comp.get("mode") != mode or (mode == "rolling" and comp["horizon"] != validation_horizon):
        comp = engine.evaluate(series, period, mode, validation_horizon, progress)
    if path == "/compare":
        return comp
    horizon, confidence, seed = p["horizon"], p["confidence"], p["seed"]
    if type(horizon) is not int or not 1 <= horizon <= engine.MAX_HORIZON or confidence not in (.8, .9, .95, .99):
        raise ValueError("Проверьте горизонт и уровень интервала.")
    if type(seed) is not int or not 0 <= seed <= 2**32-1:
        raise ValueError("Проверьте начальное число генератора.")
    result, paths = engine.forecast(series, offset, period, comp, horizon, confidence, p["model"], seed,
                                    (source.get("lowerBound"), source.get("upperBound")),
                                    p.get("residualWindow", "all"), p.get("residualFrom", ""), p.get("residualTo", ""))
    return dict(result, id=uuid4().hex, comparison=comp,
                histograms=[engine.histogram(paths, h) for h in range(1, horizon + 1)],
                trajectory=paths[:, 0].tolist())

