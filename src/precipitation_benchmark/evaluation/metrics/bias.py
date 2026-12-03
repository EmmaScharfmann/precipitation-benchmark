"""Bias of the ensemble mean: is the forecast too wet or too dry on average?"""

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide


class Bias(Metric):
    """Mean of (ensemble mean - observation), in mm. 0 is unbiased; positive is too wet."""

    name = "bias"
    description = "Average error of the ensemble mean (mm): positive means too wet."

    def components(self, inputs):
        return {"count": inputs.count, "bias_error": inputs.sum_over_space(inputs.mean_error)}

    def scores(self, sums, context):
        return {"bias_mm": divide(sums["bias_error"], sums["count"])}
