"""Reproduce the browser's fitted, transformed ARIMA parameters on native Statsmodels."""
import json
import sys

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .reference_browser import cases


def main():
    frames = cases()
    result = {}
    for key, spec in json.load(sys.stdin).items():
        scale, center = spec["scale"], spec["center"]
        y = frames[key].Value.to_numpy(dtype=float)
        log = spec["transform"] == "log"
        z = np.log(y) if log else y
        fit = SARIMAX((z-center)/scale,order=tuple(spec["order"]),seasonal_order=tuple(spec["seasonal"]),
                      trend="c").filter(spec["coefficients"])
        def restore(x):
            x = x*scale+center
            return np.exp(x) if log else x
        predicted = fit.get_forecast(5)
        start = max(1, fit.loglikelihood_burn)
        errors = y[start:] - restore(fit.fittedvalues[start:])
        result[key] = dict(point=(restore(predicted.predicted_mean)+spec["bias"]).tolist(),
                           bounds=(restore(predicted.conf_int())+spec["bias"]).tolist(),
                           sse=float(np.sum(errors**2)))
    json.dump(result,sys.stdout,allow_nan=False)


if __name__ == "__main__":
    main()
