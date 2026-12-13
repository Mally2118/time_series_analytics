import csv
import json
from contextlib import contextmanager
from io import BytesIO, StringIO
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import data, engine

app = FastAPI(title="TimeSeries Analytics")
sessions = {}
session_lock = Lock()
compute_slots = BoundedSemaphore(2)
TTL = 3600


@contextmanager
def session(request, response):
    now = monotonic()
    key = request.cookies.get("ts_session")
    with session_lock:
        for expired, record in list(sessions.items()):
            if now - record["time"] > TTL and not record["lock"].locked():
                del sessions[expired]
        if key not in sessions:
            if len(sessions) >= 24:
                raise HTTPException(503, "Сервер занят. Повторите запрос позже.")
            key = uuid4().hex
            sessions[key] = {"time": now, "lock": Lock(), "results": {}}
            response.set_cookie("ts_session", key, httponly=True, samesite="strict",
                                secure=request.url.scheme == "https")
        record = sessions[key]
        if not record["lock"].acquire(blocking=False):
            raise HTTPException(409, "Запрос по этой сессии уже выполняется.")
        record["time"] = now
    try:
        yield record
    finally:
        record["lock"].release()


@app.middleware("http")
async def restrict_body(request: Request, call_next):
    if request.url.path == "/api/upload":
        length = request.headers.get("content-length")
        if length is None or not length.isdecimal():
            return JSONResponse({"detail": "Требуется размер файла в заголовке запроса."}, 411)
        if int(length) > data.MAX_FILE + 65536:
            return JSONResponse({"detail": "Файл превышает 8 МБ."}, 413)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def input_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, 422)


@app.exception_handler(RequestValidationError)
async def validation_error(_request, _exc):
    return JSONResponse({"detail": "Проверьте параметры запроса, включая горизонт, уровень интервала и seed."}, 422)


class Selection(BaseModel):
    repair: dict | None = None
    sheet: str | None = None
    date: str = Field(max_length=1024)
    value: str = Field(max_length=1024)
    frequency: str | None = Field(default=None, max_length=16)
    units: str = Field(default="", max_length=60)
    indicator: str = Field(default="", max_length=60)
    lowerBound: float | None = None
    upperBound: float | None = None


class ValidationParams(BaseModel):
    validationMode: Literal["holdout", "rolling", "walk"] = "walk"
    learningWindow: int | Literal["auto"] | None = "auto"
    ensemble: bool = False
    validationHorizon: int | None = Field(default=None, ge=1, le=engine.MAX_HORIZON, strict=True)
    trainingPreset: Literal["all","3","5","10","custom"] = "all"
    trainingFrom: str = ""
    trainingTo: str = ""


class ForecastParams(ValidationParams):
    residualWindow: Literal["all", "24", "36", "60", "custom"] = "all"
    residualFrom: str = ""
    residualTo: str = ""
    horizon: int = Field(ge=1, le=engine.MAX_HORIZON, strict=True)
    confidence: Literal[0.8, 0.9, 0.95, 0.99] = 0.95
    model: Literal["auto", "naive", "winters", "damped_holt", "arima"] = "auto"
    seed: int = Field(default=42, ge=0, le=4294967295, strict=True)


@contextmanager
def open_book(raw, filename):
    try:
        book = data.workbook(raw, filename)
    except ValueError as exc:
        if Path(filename).suffix.lower() not in (".xlsx", ".xls", ".csv", ".tsv"):
            raise
        raise ValueError("Не удалось прочитать файл. Проверьте формат и содержимое.") from exc
    except Exception as exc:
        raise ValueError("Не удалось прочитать файл. Проверьте формат и содержимое.") from exc
    try:
        yield book
    finally:
        if isinstance(book, pd.ExcelFile):
            book.close()


def preview(book, sheet):
    sheets = book.sheet_names if isinstance(book, pd.ExcelFile) else []
    selected = sheet or (sheets[0] if sheets else None)
    try:
        frame = data.sheet_frame(book, selected)
    except ValueError as exc:
        if not sheets or selected not in sheets:
            raise
        return {"sheets": sheets, "sheet": selected, "columns": [], "rows": [],
                "count": 0, "issue": str(exc)}
    return {"sheets": sheets, "sheet": selected, "columns": frame.columns.tolist(),
            "rows": json.loads(frame.head(10).to_json(orient="values", date_format="iso")),
            "count": len(frame)}


@app.get("/api/config")
def config():
    return {"frequencies": data.FREQUENCIES, "models": engine.MODELS, "maxHorizon": engine.MAX_HORIZON,
            "demos": data.demo_catalog()}


@app.post("/api/upload")
def upload(request: Request, response: Response, file: UploadFile = File()):
    try:
        raw = file.file.read(data.MAX_FILE + 1)
    finally:
        file.file.close()
    if len(raw) > data.MAX_FILE:
        raise HTTPException(413, "Файл превышает 8 МБ.")
    filename = file.filename or ""
    with session(request, response) as record, open_book(raw, filename) as book:
        result = preview(book, None)
        record["upload"] = raw, filename
        return {**result, "filename": filename}


def require(record, key, message):
    if key not in record:
        raise HTTPException(409, message)
    return record[key]


@app.get("/api/preview")
def get_preview(request: Request, response: Response, sheet: str):
    with session(request, response) as record:
        raw, filename = require(record, "upload", "Сначала загрузите файл.")
        with open_book(raw, filename) as book:
            return {**preview(book, sheet), "filename": filename}


def set_series(record, frame, selection, name):
    series, offset, period = data.prepare(frame, selection.date, selection.value, selection.frequency,allow_gaps=True)
    series,report = data.resolve_gaps(series,offset,selection.repair or {})
    if report:
        return dict(report=report)
    analysis = {**data.describe(series, offset, period), "name": name, "valueName": selection.value,
                "repairs":series.attrs.get("repairs",[]), **data.indicator_metadata(selection.model_dump())}
    record.update(dataset=(series, offset, period), analysis=analysis, results={})
    record.pop("comparison", None)
    return analysis


@app.post("/api/validate")
def validate(selection: Selection, request: Request, response: Response):
    with session(request, response) as record:
        raw, filename = require(record, "upload", "Сначала загрузите файл.")
        with open_book(raw, filename) as book:
            result = set_series(record, data.sheet_frame(book, selection.sheet), selection, filename)
        return result


@app.post("/api/demo/{key}")
def demo(key: str, request: Request, response: Response):
    if key not in data.DEMOS:
        raise HTTPException(404, "Демонстрационный ряд не найден.")
    name, filename = data.DEMOS[key]
    with session(request, response) as record:
        frame = pd.read_csv(data.EXAMPLES / filename, sep="\t")
        return set_series(record, frame, Selection(date="Date", value="Value",units=data.DEMO_UNITS.get(key,""),
                                                  indicator=data.DEMO_INDICATORS.get(key,"")), name)


@app.get("/api/analysis")
def analysis(request: Request, response: Response):
    with session(request, response) as record:
        return require(record, "analysis", "Сначала подтвердите загрузку ряда.")


@app.get("/api/prepared.xlsx")
def prepared(request: Request, response: Response):
    with session(request,response) as record:
        payload = data.prepared_excel(require(record,"analysis","Подтвердите загрузку ряда."))
        return Response(payload,media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition":"attachment; filename=prepared.xlsx"})


@contextmanager
def computation():
    if not compute_slots.acquire(blocking=False):
        raise HTTPException(503, "Идут вычисления для других сессий. Повторите запрос позже.")
    try:
        yield
    finally:
        compute_slots.release()


def model_comparison(record, params):
    series, offset, period = require(record, "dataset", "Сначала подтвердите загрузку ряда.")
    comp,selected = engine.compare_window(series,offset,period,params.model_dump(),record.get("comparison"),
                                          economics=dict(indicator=record["analysis"].get("indicator","")))
    record["comparison"] = comp
    return comp,selected


@app.post("/api/compare")
def compare(request: Request, response: Response, params: ValidationParams | None = None):
    with session(request, response) as record, computation():
        return model_comparison(record, params or ValidationParams())[0]


@app.post("/api/forecast")
def predict(params: ForecastParams, request: Request, response: Response):
    with session(request, response) as record, computation():
        dataset = require(record, "dataset", "Сначала подтвердите загрузку ряда.")
        signature = tuple(params.model_dump().values())
        comp,selected = model_comparison(record, params)
        for result, _, cached in record["results"].values():
            if cached == signature:
                return {**result, "comparison": comp}
        try:
            result, simulations = engine.forecast(
                selected, *dataset[1:], comp, horizon=params.horizon,
                confidence=params.confidence, choice=params.model, seed=params.seed,
                bounds=(record["analysis"]["lowerBound"], record["analysis"]["upperBound"]),
                residual_window=params.residualWindow, residual_from=params.residualFrom, residual_to=params.residualTo,
            )
        except (OverflowError, pd.errors.OutOfBoundsDatetime) as exc:
            raise ValueError("Горизонт выходит за пределы допустимых дат.") from exc
        result["id"] = uuid4().hex
        result["inflation"] = engine.derived_inflation(selected,result["forecast"],record["analysis"]["indicator"],dataset[2])
        histograms = [engine.histogram_counts(path) for path in simulations] if simulations is not None else []
        if len(record["results"]) >= 5:
            del record["results"][next(iter(record["results"]))]
        record["results"][result["id"]] = result, histograms, signature
        return {**result, "comparison": comp}


@app.get("/api/forecast-end")
def forecast_end(request: Request, response: Response, horizon: int, trainingPreset: str = "all",
                 trainingFrom: str = "", trainingTo: str = ""):
    with session(request, response) as record:
        series, offset, _ = require(record, "dataset", "Подтвердите загрузку ряда.")
        start,end = engine.history_window(series,locals())
        return {"date": engine.forecast_end(series.iloc[start:end], offset, horizon)}


def get_result(record, key):
    if key not in record["results"]:
        raise HTTPException(404, "Расчёт недоступен. Постройте прогноз снова.")
    return record["results"][key]


@app.get("/api/calculations/{key}")
def calculations(key: str, request: Request, response: Response, step: int = 1):
    with session(request, response) as record:
        result, histograms, _ = get_result(record, key)
        if not 1 <= step <= result["horizon"]:
            raise ValueError("Этот шаг выходит за горизонт прогноза.")
        return {"histogram": engine.histogram_rows(*histograms[step - 1]) if histograms else [], "details": result["details"],
                "forecast": result["forecast"][step - 1]}


@app.get("/api/export/{key}/{kind}")
def export(key: str, kind: Literal["csv", "xlsx"], request: Request, response: Response):
    with session(request, response) as record:
        result, _, _ = get_result(record, key)
        rows = result["forecast"]
        headers = ["Дата", "Точечный прогноз", "Нижняя граница", "Верхняя граница"]
        if kind == "csv":
            output = StringIO()
            writer = csv.writer(output)
            writer.writerow(headers)
            writer.writerows(row.values() for row in rows)
            payload = output.getvalue().encode("utf-8-sig")
            mime = "text/csv; charset=utf-8"
        else:
            output = BytesIO()
            frame = pd.DataFrame(rows)
            frame["date"] = pd.to_datetime(frame["date"], format="mixed")
            frame.to_excel(output, index=False, header=headers, engine="openpyxl")
            payload = output.getvalue()
            mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        return Response(payload, media_type=mime, headers={
            "Content-Disposition": f'attachment; filename="forecast.{kind}"',
        })


dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")

