import pytest
import numpy as np

from backend.browser import dispatch
from backend.engine import histogram


def test_histogram_nearly_constant_at_float_resolution():
    bins = histogram(np.array([[30., np.nextafter(30.,float("inf"))]]), 1)
    assert sum(row["count"] for row in bins) == 2
    assert all(row["lower"] < row["upper"] for row in bins)


def test_tsv_header_grouped_numbers_and_units():
    source = "Название показателя\nМетаданные\nГод\tВыпуск\n"
    source += "".join(f"{year}\t1\u202f234,5\n" for year in range(1991,1999))
    payload = {"filename":"sample.tsv","header":3,"date":"Год","value":"Выпуск","units":"руб."}
    raw = source.encode()
    preview = dispatch("/preview",payload,None,raw)
    assert preview["columns"] == ["Год","Выпуск"]
    result = dispatch("/validate",payload,None,raw)
    assert result["stats"]["mean"] == 1234.5
    assert result["diagnostics"]["r2"] is None
    assert result["units"] == "руб."


def test_invalid_cell_shows_original_value_and_row():
    header = "Название\nДата\tЦена\n"
    body = "".join(f"{year}\t{'NA' if year == 2002 else 4}\n" for year in range(2000,2008))
    payload = {"filename":"sample.tsv","header":2,"date":"Дата","value":"Цена"}
    with pytest.raises(ValueError,match=r"5 \('NA'\)"):
        dispatch("/validate",payload,None,(header+body).encode())

