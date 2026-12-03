"""Brier score: is the predicted chance of rain above a threshold right?"""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide, threshold_name


class BrierScore(Metric):
    """Mean of (probability - outcome)², with the probability the share of members above the threshold.

    Lower is better, from 0. For rare events, such as heavy rain, a forecast that rarely predicts them gets a low score
    easily, so compare forecasts with each other rather than reading the value alone.
    """

    name = "brier"
    description = "Error of the predicted probability of rain above each threshold."

    def components(self, inputs):
        squared_errors = [
            inputs.sum_over_space((inputs.probability(threshold) - inputs.outcome(threshold)) ** 2)
            for threshold in inputs.context.thresholds
        ]
        return {"count": inputs.count, "brier_squared_error": np.stack(squared_errors, 1)}

    def scores(self, sums, context):
        return {
            f"brier_{threshold_name(threshold)}": divide(sums["brier_squared_error"][i], sums["count"])
            for i, threshold in enumerate(context.thresholds)
        }
