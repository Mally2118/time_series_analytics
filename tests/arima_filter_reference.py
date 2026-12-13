"""Reproduce the browser's fitted, transformed ARIMA parameters on native Statsmodels."""
import json
import sys

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from .reference_browser import cases


def main():
    frames = cases()
    result = {}
    for key, spec in json.load(sys.stdin).items():
        scale, center = spec["scale"], spec["center"]
        y = frames[key].Value.to_numpy(dtype=float)
        p, d, q = spec["order"]
        fit = ARIMA((y-center)/scale, order=(p,d,q), trend="n" if d else "c").filter(spec["coefficients"])
        predicted = fit.get_forecast(5)
        start = max(1, fit.loglikelihood_burn)
        errors = y[start:] - (fit.fittedvalues[start:]*scale+center)
        result[key] = dict(point=(predicted.predicted_mean*scale+center).tolist(),
                           bounds=(predicted.conf_int()*scale+center).tolist(),
                           sse=float(np.sum(errors**2)))
    json.dump(result,sys.stdout,allow_nan=False)


if __name__ == "__main__":
    main()
