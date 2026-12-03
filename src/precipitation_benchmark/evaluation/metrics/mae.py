"""Mean absolute error of the ensemble mean."""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide


class MeanAbsoluteError(Metric):
    """Mean of |ensemble mean - observation|, in mm. Lower is better."""

    name = "mae"
    description = "Average absolute error of the ensemble mean (mm)."

    def components(self, inputs):
        return {"count": inputs.count, "mae_error": inputs.sum_over_space(np.abs(inputs.mean_error))}

    def scores(self, sums, context):
        return {"mae_mm": divide(sums["mae_error"], sums["count"])}
