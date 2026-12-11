import csv
from io import BytesIO, StringIO

import pandas as pd
import pytest
import xlwt
from fastapi.testclient import TestClient

from backend.data import EXAMPLES, MAX_FILE
from backend.main import app, sessions


@pytest.fixture
def client():
    sessions.clear()
    with TestClient(app) as c:
        yield c


def sample_xls():
    book = xlwt.Workbook()
    for name in ("Первый","Данные"):
        sheet = book.add_sheet(name)
        for i, row in enumerate([("Год","Показатель"),*[(2000+i, 10+2*i) for i in range(12)]]):
            for j, value in enumerate(row):
                sheet.write(i,j,value)
    out = BytesIO()
    book.save(out)
    return out.getvalue()


@pytest.mark.parametrize("kind",["csv","tsv","xls","xlsx"])
def test_upload_select_and_analyze(client, kind):
    data = b"Year;Amount\n"+b"".join(f"{2000+i};{i},5\n".encode() for i in range(12))
    selection = {"date":"Year","value":"Amount"}
    if kind == "tsv":
        data = (EXAMPLES/"annual.tsv").read_bytes()
        selection = {"date":"Date","value":"Value"}
    elif kind == "xls":
        data = sample_xls()
        selection = {"sheet":"Данные","date":"Год","value":"Показатель"}
    elif kind == "xlsx":
        out = BytesIO()
        with pd.ExcelWriter(out,engine="openpyxl") as writer:
            pd.DataFrame({"Описание":["Данные находятся на втором листе"]}).to_excel(writer,sheet_name="Лист 1",index=False)
            pd.read_excel(EXAMPLES/"monthly.xlsx").to_excel(writer,sheet_name="Месяцы",index=False)
        data = out.getvalue()
        selection = {"sheet":"Месяцы","date":"Date","value":"Value"}
    response = client.post("/api/upload",files={"file":("test."+kind,data)})
    assert response.status_code == 200,response.text
    if kind == "xlsx":
        assert response.json()["issue"] and response.json()["columns"] == []
    if "sheet" in selection:
        assert selection["sheet"] in response.json()["sheets"]
        peek = client.get("/api/preview",params={"sheet":selection["sheet"]})
        assert peek.json()["sheet"] == selection["sheet"]
        assert peek.json()["columns"] == [selection["date"],selection["value"]]
    result = client.post("/api/validate",json=selection)
    assert result.status_code==200,result.text
    stats = result.json()["stats"]
    assert stats["count"] >= 8
    assert stats["freq"] == ("MS" if kind=="xlsx" else "YS-JAN")
    assert client.get("/api/analysis").json()==result.json()


def test_full_api_flow(client):
    assert client.post("/api/demo/monthly").status_code == 200
    comparison=client.post("/api/compare").json()
    assert comparison["winner"]=="winters"
    params={"horizon":5,"confidence":.95,"seed":42}
    response = client.post("/api/forecast",json=params)
    assert response.status_code==200,response.text
    result = response.json()
    key=result["id"]
    assert client.post("/api/forecast",json=params).json()["id"]==key
    calc=client.get(f"/api/calculations/{key}?step=5").json()
    assert sum(x["count"] for x in calc["histogram"])==5000
    assert calc["forecast"]==result["forecast"][4]
    assert client.get(f"/api/calculations/{key}?step=6").status_code==422
    csv_result=client.get(f"/api/export/{key}/csv")
    assert len(list(csv.reader(StringIO(csv_result.content.decode("utf-8-sig")))))==6
    excel=client.get(f"/api/export/{key}/xlsx")
    exported=pd.read_excel(BytesIO(excel.content))
    assert exported.shape==(5,4)
    assert exported.iloc[0,1]==pytest.approx(result["forecast"][0]["point"])
    with TestClient(app) as stranger:
        assert stranger.get(f"/api/export/{key}/csv").status_code==404
        assert stranger.get("/api/analysis").status_code==409
    manual=client.post("/api/forecast",json={**params,"model":"naive","horizon":3,"confidence":.8}).json()
    assert manual["model"]=="naive" and len(manual["forecast"])==3
    assert client.post("/api/demo/annual").status_code==200
    assert client.get(f"/api/export/{key}/csv").status_code==404
    assert client.post("/api/forecast",json={**params,"model":"winters"}).status_code==422


def test_bad_requests(client):
    assert client.post("/api/upload",files={"file":("large.csv",b"x"*(MAX_FILE+1))}).status_code==413
    assert client.post("/api/upload",files={"file":("broken.xlsx",b"xyz")}).status_code==422
    assert client.post("/api/forecast",json={"horizon":5000}).status_code==422
    assert client.post("/api/forecast",json={"horizon":3,"confidence":.92}).status_code==422
    assert client.post("/api/upload",files={"file":("small.csv",b"a,b\nwrong,another")}).status_code==200
    assert client.post("/api/validate",json={"date":"a","value":"a"}).status_code==422

