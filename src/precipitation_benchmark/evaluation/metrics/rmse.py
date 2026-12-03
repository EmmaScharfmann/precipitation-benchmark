"""Root mean square error of the ensemble mean."""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide


class RootMeanSquareError(Metric):
    """Square root of the mean of (ensemble mean - observation)², in mm. Lower is better.

    Large errors weigh more. It rewards smooth forecasts that spread a little rain everywhere, since the mean of an
    uncertain forecast minimizes it.
    """

    name = "rmse"
    description = "Typical error of the ensemble mean (mm), with more weight on large errors."

    def components(self, inputs):
        return {"count": inputs.count, "squared_error": inputs.squared_error}

    def scores(self, sums, context):
        return {"rmse_mm": float(np.sqrt(divide(sums["squared_error"], sums["count"])))}
